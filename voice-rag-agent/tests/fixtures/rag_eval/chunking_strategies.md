# Chunking Strategies

## Fixed-Size Windows

A fixed-size chunker slides a window of a set number of tokens over the
document text, with a configurable overlap between consecutive windows so
a sentence spanning a boundary still appears intact in at least one
chunk.

## Structural Chunking

A structural chunker splits on document headings first, tracking the
heading path so every chunk knows which section it belongs to. This is
preferred whenever the source document has real structure, since it keeps
each chunk topically coherent rather than cutting mid-thought at an
arbitrary token count.

## Sizing Rule of Thumb

Chunks should be small enough for precise retrieval but large enough to
be self-contained: roughly 200 to 500 tokens is a reasonable starting
point, validated against real content rather than assumed.
