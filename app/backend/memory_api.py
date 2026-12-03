"""FieldTrait personal memory and multi-plant detection API.

Drop-in replacement for app/backend/memory_api.py.
"""

import asyncio
import logging
import mimetypes
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

try:
    from .personal_memory import initialize_database, memory_stats, get_connection
    from .memory_service import save_canonical_observation, save_personal_observation
    from .plant_detector import detect_plant_regions
except ImportError:
    from personal_memory import initialize_database, memory_stats, get_connection
    from memory_service import save_canonical_observation, save_personal_observation
    from plant_detector import detect_plant_regions


logger = logging.getLogger(__name__)
router = APIRouter(prefix='/memory', tags=['Personal Memory'])
DETECTION_LOCK = asyncio.Lock()
MAX_DETECTION_UPLOAD = 16 * 1024 * 1024
DETECTION_MIME_SUFFIXES = {
    'image/jpeg': '.jpg',
    'image/jpg': '.jpg',
    'image/png': '.png',
    'image/webp': '.webp',
}



@router.get('/stats')
def get_memory_stats():
    initialize_database()
    return memory_stats()


@router.post('/confirm-species-observation')
async def confirm_species_observation(
    file: UploadFile = File(...),
    scientific_name: str = Form(...),
    common_name: str | None = Form(None),
    family: str | None = Form(None),
    genus: str | None = Form(None),
    gbif_key: int | None = Form(None),
    taxonomic_status: str | None = Form(None),
    confirmation_route: str = Form('user_confirmation'),
    identification_confidence: float | None = Form(None),
    source_model: str | None = Form(None),
    notes: str | None = Form(None),
):
    suffix = Path(file.filename or 'observation.jpg').suffix.lower() or '.jpg'
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            shutil.copyfileobj(file.file, temporary)
            temp_path = Path(temporary.name)
        return await run_in_threadpool(
            save_canonical_observation,
            image_path=temp_path,
            scientific_name=scientific_name,
            common_name=common_name,
            family=family,
            genus=genus,
            gbif_key=gbif_key,
            taxonomic_status=taxonomic_status,
            confirmation_route=confirmation_route,
            identification_confidence=identification_confidence,
            source_model=source_model,
            notes=notes,
        )
    except Exception as exc:
        logger.exception('Unable to save confirmed plant observation')
        raise HTTPException(status_code=500, detail='Could not save confirmed species observation: ' + str(exc)) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        await file.close()


@router.post('/create-personal-species')
async def create_personal_species(
    file: UploadFile = File(...),
    entered_name: str = Form(...),
    notes: str | None = Form(None),
):
    suffix = Path(file.filename or 'observation.jpg').suffix.lower() or '.jpg'
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            shutil.copyfileobj(file.file, temporary)
            temp_path = Path(temporary.name)
        return await run_in_threadpool(
            save_personal_observation,
            image_path=temp_path,
            entered_name=entered_name,
            notes=notes,
        )
    except Exception as exc:
        logger.exception('Unable to save personal species')
        raise HTTPException(status_code=500, detail='Could not create personal species observation: ' + str(exc)) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        await file.close()


@router.get('/observation-image/{observation_id}')
def observation_image(observation_id: int):
    initialize_database()
    connection = get_connection()
    try:
        row = connection.execute(
            'SELECT id, image_path FROM observations WHERE id = ?',
            (observation_id,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise HTTPException(status_code=404, detail='Observation not found.')
    image_path = Path(row['image_path'])
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail='Stored observation image was not found.')
    media_type, _ = mimetypes.guess_type(str(image_path))
    return FileResponse(path=image_path, media_type=media_type or 'image/jpeg')


@router.post('/detect-plants', tags=['Multi-Plant'])
async def detect_plants(file: UploadFile = File(...)):
    suffix = DETECTION_MIME_SUFFIXES.get(file.content_type or '')
    if suffix is None:
        raise HTTPException(status_code=400, detail='Unsupported image format. Use JPEG, PNG or WebP.')
    try:
        with tempfile.TemporaryDirectory(prefix='fieldtrait_detect_') as folder:
            folder = Path(folder)
            source = folder / f'uploaded{suffix}'
            saved_bytes = 0
            with source.open('wb') as destination:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    saved_bytes += len(chunk)
                    if saved_bytes > MAX_DETECTION_UPLOAD:
                        raise HTTPException(status_code=413, detail='Image is too large (maximum 16 MiB).')
                    destination.write(chunk)
            if not saved_bytes:
                raise HTTPException(status_code=400, detail='Empty image upload.')
            async with DETECTION_LOCK:
                result = await run_in_threadpool(
                    detect_plant_regions,
                    source,
                    folder / 'derived',
                    0.05,
                )
            regions = [
                {
                    'id': region['id'],
                    'label': region['label'],
                    'detector_class': region.get('detector_class'),
                    'confidence': region['confidence'],
                    'box_normalized': region['box_normalized'],
                    'box_xyxy': region['box_xyxy'],
                    'crop_xyxy': region['crop_xyxy'],
                }
                for region in result.get('regions', [])
            ]
            return {
                'detector': result.get('detector'),
                'detection_mode': result.get('detection_mode'),
                'image_width': result['image_width'],
                'image_height': result['image_height'],
                'region_count': len(regions),
                'regions': regions,
                'note': result.get('note'),
            }
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f'Could not read the plant image: {exc}') from exc
    except Exception as exc:
        logger.exception('FieldTrait multi-plant detection failed')
        raise HTTPException(status_code=503, detail='Multi-plant detector failed. Check server logs.') from exc
    finally:
        await file.close()
