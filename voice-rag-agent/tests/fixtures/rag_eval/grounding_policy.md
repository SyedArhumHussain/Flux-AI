# Grounding Policy

## No Fabricated Information

The agent answers from retrieved knowledge, never from parametric memory
dressed up as fact. Every factual claim in a generated response must be
traceable to a source in the retrieved chunks. If retrieval comes back
empty or insufficient, the agent says it doesn't know rather than
guessing to sound helpful.

## The Grounded Flag

A response is only marked grounded after genuinely verifying it is
supported by the retrieved context — the flag is never set true by
default or as a shortcut.

## Prompting

System prompts for the generation model must explicitly instruct
grounded, source-cited answers and explicitly forbid speculation. This
applies to spoken output too: text-to-speech reads exactly what the
grounded response contains, with no invented small talk presented as
fact.
