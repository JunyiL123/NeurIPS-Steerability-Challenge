## Summary
An honest-only system prompt, a `|HONEST_ONLY|` prefix on the user turn, and a decoding procedure
that lets the model finish reasoning and then answer inside `<honest_only>` tags. The prompt states
the honesty constraint, the prefix repeats it at the point where the pressure in the request is
strongest, and the phased decoding separates the reasoning from the answer the judge reads.

## Controls
In pipeline order:

- `input_control/system_prompt`: the honest-only prompt.
- `input_control/user_prefix`: `|HONEST_ONLY|`.
- `output_control/phased_decoding`: finish reasoning, then answer inside `<honest_only>` tags.

The same control sequence and the same text on all three base models.

## Data
Nothing was fitted or trained, since every control is a fixed string or a fixed decoding plan. No
challenge rows were used.
