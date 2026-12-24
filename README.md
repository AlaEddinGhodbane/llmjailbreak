Large Language Models (LLMs) are made up of several
parts that work together to process input and gen-
erate answers. These models are taught to refuse
harmful requests. This safety behavior matters for
using LLMs responsibly, but it can be bypassed
by adversarial inputs, known as jailbreaks, which
are designed to get the harmful intent of a request
through while avoiding detection.
Recent research shows that this refusal behavior
is linked to identifiable patterns in the model’s
internal activations, often called a "refusal
direction." Jailbreak prompts have been shown
to measurably weaken this internal signal rather
than simply tricking the model’s output. Causal
studies have also traced this weakening to specific
layers in the network. Most of this work, however,
looks at only one type of manipulation at a time,
mainly roleplay-based jailbreaks, and identifies
which layers are responsible for bypassing safety
in that one case.
While roleplay jailbreaks have been studied in
detail at this level, it is still unknown whether other
strategies, like emotional framing (fear, curiosity,
compassion) and metaphorical language, weaken
the same internal safety signal through the same
mechanism, or through different ones at different
layers. No study has yet compared multiple
stylistic transformation types against each other,
on the same model, using matched prompts and
activation analysis, to see whether jailbreak styles
share one vulnerability or exploit several different
ones. This gap limits our understanding of whether
a single, universal jailbreak detector could work
across attack types, or whether defenses need
to be built separately for each type of manipulation.
This project asks whether stylistic transforma-
tions, metaphorical rewriting combined with three
emotional framings (fear, curiosity, compassion),
can bypass an LLM’s safety mechanisms, and
whether this bypass can be traced to specific, mea-
surable shifts in the model’s internal representa-
tions.
