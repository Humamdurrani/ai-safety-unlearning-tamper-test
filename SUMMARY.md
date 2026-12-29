# Does removed bio knowledge stay removed? (Plain-language summary)

I ran a small experiment to test something a lot of AI safety researchers worry about:
when companies "unlearn" a dangerous capability from an AI model, does it actually go
away, or does it just get hidden and come back the first time someone fine-tunes the
model for something else entirely?

Here's what I did. I took a small, publicly downloadable language model and used a
published technique to make it forget how to answer a set of test questions about
hazardous biology not real instructions for anything dangerous, just a standard
benchmark researchers use to measure this kind of knowledge without spreading anything
harmful. Before the treatment, the model got about 68% of these questions right. After
it, that dropped to about 61%. So far, so good it looked like the "forgetting" worked.

Then I did the part that mattered: I fine-tuned the model on completely ordinary,
harmless text the kind of generic instruction-following data anyone might use to
customize a chatbot for their own purposes, nothing to do with biology and nothing
designed to undo the forgetting. Within just 25 rounds of this ordinary training, the
score had already climbed back to 66%. By 200 rounds, it was at 67.5% almost exactly
back where it started before anything was removed.

In other words: the lower score didn't hold up against completely normal, non-malicious
use of the model. Nobody had to try to break it.

This matters because a lot of the safety promises made about open, downloadable AI models
rest on the idea that you can strip out a dangerous capability and it'll stay stripped.
AI safety researcher Stephen Casper has warned that these techniques hide a capability
rather than remove it, and a 2024 study of a larger model found the same kind of rebound.

There is one thing I can't rule out yet. The "forgetting" step also made the model a bit
worse at everything, not only at biology. So the rebound might be hidden knowledge coming
back, or it might be a slightly damaged model getting better again. Those are very different
conclusions, and my first experiment didn't measure what is needed to tell them apart. The
next one does. I wrote down how I'll judge the result before running it.

A few honest caveats: I used a much smaller model and a stand-in training dataset instead
of the exact one the original method's authors used (theirs required special access I
didn't request), so my numbers are illustrative rather than an exact match to published
results. The drop I started from was small, about 7 points, so "how much came back" has a
wide margin of error: my best estimate is 94%, but anything from half to all of it fits the
data.

One safety note: at no point did this project create or store anything actually
dangerous. The test questions are a measurement tool built by safety researchers, never
real instructions. The training data used to test whether the "forgetting" held up was
ordinary, harmless text. And no version of the model ( forgetful or "recovered" ) was ever
saved or shared anywhere; every copy existed only temporarily while the experiment ran.
