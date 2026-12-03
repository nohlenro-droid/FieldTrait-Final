from pathlib import Path
import torch


PROJECT_ROOT = Path(
    r"."
)

TRAIT_MODEL = (
    PROJECT_ROOT
    / "models"
    / "final"
    / "FieldTrait_full_finetune_export"
    / "efficientnet_b0_full_finetune_multitask_v1.pt"
)

SPECIES_MODEL = (
    PROJECT_ROOT
    / "models"
    / "final"
    / "species"
    / "species_b0_best_model.pt"
)


def inspect_checkpoint(name, path):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print("Path:", path)
    print("Exists:", path.exists())

    if not path.exists():
        return

    print(
        "Size:",
        round(path.stat().st_size / 1024**2, 2),
        "MB"
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("\nObject type:")
    print(type(checkpoint))

    if isinstance(checkpoint, dict):
        print("\nTop-level keys:")

        for key in checkpoint.keys():
            value = checkpoint[key]

            if isinstance(value, dict):
                print(
                    f"  {key}: dict "
                    f"({len(value)} entries)"
                )

            elif isinstance(value, (list, tuple)):
                print(
                    f"  {key}: "
                    f"{type(value).__name__} "
                    f"(length {len(value)})"
                )

            elif torch.is_tensor(value):
                print(
                    f"  {key}: tensor "
                    f"{tuple(value.shape)}"
                )

            else:
                print(
                    f"  {key}: "
                    f"{type(value).__name__} = "
                    f"{value}"
                )

        # Inspect model weights without printing tensors
        possible_state_keys = [
            "model_state_dict",
            "state_dict",
            "model"
        ]

        for state_key in possible_state_keys:
            if (
                state_key in checkpoint
                and isinstance(
                    checkpoint[state_key],
                    dict
                )
            ):
                state_dict = checkpoint[state_key]

                print(
                    f"\nFirst 15 keys in "
                    f"'{state_key}':"
                )

                for key in list(
                    state_dict.keys()
                )[:15]:
                    tensor = state_dict[key]

                    if torch.is_tensor(tensor):
                        print(
                            f"  {key}: "
                            f"{tuple(tensor.shape)}"
                        )
                    else:
                        print(
                            f"  {key}: "
                            f"{type(tensor)}"
                        )

                print(
                    "\nLast 10 keys:"
                )

                for key in list(
                    state_dict.keys()
                )[-10:]:
                    tensor = state_dict[key]

                    if torch.is_tensor(tensor):
                        print(
                            f"  {key}: "
                            f"{tuple(tensor.shape)}"
                        )
                    else:
                        print(
                            f"  {key}: "
                            f"{type(tensor)}"
                        )

                break

    else:
        print(
            "\nCheckpoint is not a dictionary."
        )


inspect_checkpoint(
    "TRAIT MODEL",
    TRAIT_MODEL
)

inspect_checkpoint(
    "SPECIES MODEL",
    SPECIES_MODEL
)