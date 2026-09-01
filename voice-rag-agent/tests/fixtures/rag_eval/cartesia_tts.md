# Text-to-Speech

## Streaming Synthesis

Cartesia synthesizes the agent's spoken reply. Synthesis begins on the
first complete clause emitted by the streaming LLM rather than waiting for
the full response, so the caller hears the beginning of the answer while
the rest is still being generated.

## Voice Configuration

The default synthesis model is `sonic-3`, configured via
`CARTESIA_MODEL`. A specific voice is selected with `CARTESIA_VOICE_ID`.
Time-to-first-byte for the first audio chunk is budgeted at 80
milliseconds.

## Barge-In Cancellation

If the caller starts speaking while Cartesia is still streaming audio, the
in-flight synthesis for that turn is cancelled immediately so the agent
does not talk over the caller.
