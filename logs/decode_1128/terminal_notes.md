
## Low perplexity can accompany repetition

Two settings fell below the specified real-text PPL reference. We read five fixed-index samples from each. Draft-8 AR at top_p 0.9 had PPL 26.57 [23.85, 29.27]. Its samples included recognizable dialogue and occasional word repetition. At 256 calls and top_p 0.9, the teacher had PPL 26.28 [22.00, 31.43], entropy 3.832 [3.654, 4.005] and 17.0 [12.9, 21.2]% repeated four-grams. Two teacher samples began “a generation generation” and “comp comp comp (use comp”. The full samples included repeated command strings and number lists. The teacher's raw score at this setting cannot answer the matched-diversity question.

See Figure 1 for the real-text reference and Figure 2 for the matched comparison. Caveat — harness not validated against prior runs. Five samples per flagged setting illustrate the patterns and do not estimate their frequency.
