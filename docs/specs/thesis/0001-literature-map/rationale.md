# 0001. Literature map: rationale

- **Why port, not rewrite.** ADR 0003 chose this script. A faithful copy with its tests keeps the behaviour known. The separate-theses rule allows the move only through the ADR, so the source commit is written down.
- **Why 25 results per query, not 50.** The OpenAlex free budget may be shared on this network with the sibling (ADR 0003). Six focused queries give 137 candidates, enough to find the closest work. More queries can follow if the supervisor asks for a systematic review.
- **Why the strict "verified" bar.** The 19 entries were written from memory. In the sibling thesis, unchecked "I checked" claims were caught late. A matching DOI is not enough: the sentence must be supported. Two sentences failed this test here (the nair2020 and jungo2019 sentence), and one was overstated (isensee2021, "matter more than architectural novelty").
- **Why agents plus own checks.** The kickoff names the researcher agent. The AI re-opened the key abstracts itself (wang2019tta, jungo2019, nair2020, myronenko2019, isensee2021) before changing any text.
- **Gap rewritten, not dropped.** Wang et al. 2019 already show TTA beating a single prediction on BraTS 2017. So "TTA vs single pass" alone is not a gap. What remains is a narrower claim, written in `index.md`. AI default, human may override.
