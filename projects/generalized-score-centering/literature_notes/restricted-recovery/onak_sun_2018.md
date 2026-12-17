# Onak and Sun 2018

**Citation.** Onak and Sun, *Probability-Revealing Samples*, AISTATS 2018, PMLR 84.

**Evidence.** Definition and Sections 1--2 define a sample that exposes a label and its sampling probability. Algorithm 3 and Lemmas 6.1--6.2 use such samples for distribution testing.

**Collision.** The `(label, q_label)` observation is an established interface. The project cannot claim that revealing the probability of an observed winner is novel.

**Remaining gap.** Their target is testing, not full-vector gradient recovery. They do not provide the passive sampled-label restriction, a reversible fixed 96-bit packet, or a PSD full-gradient risk theorem for conditional count reconstruction.

**Source.** https://proceedings.mlr.press/v84/onak18a/onak18a.pdf
