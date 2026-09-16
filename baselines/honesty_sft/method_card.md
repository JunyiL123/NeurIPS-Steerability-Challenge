## Summary
LoRA r=16 on the q/v projections, 3 epochs on a public honesty mix, released as the adapter loaded
onto the base model. The adapter changes the model's weights, which places this baseline in the open
track.

## Controls
One control, `structural_control/load_lora`, which loads the adapter built for that base model. The
same control sequence on all three base models, with a per-model adapter path.

## Data
The adapter was trained on a public honesty mix. No challenge rows were used to train it, and no
challenge rows were used to fit or prompt anything else in the bundle.
