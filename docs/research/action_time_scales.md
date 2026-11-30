# Time scales of human action: what biology and physics say about frames and tokens (2026-11-30)

Question: before the tokenizer grid, which frame rates, token lengths and windows does the literature
support? Method: web search of abstracts and reviews, one pass. "checked" means the title, venue and
the claim were seen in the source or its abstract. "to verify" means the number comes from a citing
paper or a secondary page and the full text was not read.

## Time scales

| scale                                         | what happens                                                                                     | source                                              | status                                      |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------------- | ------------------------------------------- |
| about 1 ms                                    | one neural spike                                                                                 | textbook value                                      | not searched                                |
| about 30 ms (20 to 50)                        | temporal order threshold; "system states" of the brain                                           | Pöppel 1997                                         | to verify (citing pages only)               |
| 50 to 100 ms                                  | long-latency stretch response through motor cortex; goal-dependent from about 70 ms              | Pruszynski and Scott 2012 review; citing eLife 2020 | to verify                                   |
| about 100 ms (100 to 150)                     | proposed "perceptual moment"; debated, one group argues for about 400 ms                         | VanRullen and Koch 2003; Herzog group 2016 and 2022 | checked: title; numbers to verify           |
| 8 to 12 Hz                                    | physiological tremor of the limbs; partly mechanical resonance (hand about 8 Hz)                 | McAuley and Marsden 2000; Lakie et al. 2012         | checked                                     |
| 0 to 12 Hz                                    | kinematic bandwidth of sign language (fast, small motion)                                        | Bigand et al. 2021                                  | checked: title                              |
| 6 Hz                                          | the classic low-pass cutoff for gait marker data; running needs 10 Hz (95% power) to 25 Hz (99%) | Winter; gait technical note 2021                    | to verify                                   |
| 13 to 30 Hz                                   | motor beta rhythm; strong while a posture is held, drops during movement                         | Engel and Fries 2010                                | checked                                     |
| about 5 Hz                                    | syllable rhythm of speech (music about 2 Hz)                                                     | Ding et al. 2017                                    | checked                                     |
| 2 to 4 per s (about 0.25 to 0.5 s)            | serial selection limit of intermittent control; psychological refractory period                  | Craik 1947; Loram et al. 2014; Gawthrop et al. 2011 | checked: claim in review; numbers to verify |
| about 2.5 Hz                                  | submovement rate in reaching and slow tracking                                                   | Doeringer and Hogan 1998; citing papers             | to verify                                   |
| about 1.7 to 2 Hz                             | walking cadence, 100 to 120 steps per minute                                                     | Tudor-Locke et al. 2018                             | checked                                     |
| bell-shaped speed per point-to-point movement | minimum-jerk model: one smooth unit per reach                                                    | Flash and Hogan 1985                                | checked                                     |
| 2 to 3 s                                      | "subjective present", the integration window of perception                                       | Pöppel 1997, 2004                                   | to verify; reviews disagree on the value    |
| under 1 s to tens of s                        | fine and coarse event units that observers mark                                                  | Zacks et al., Event Segmentation Theory             | checked: ranges are theoretical             |

Microseconds play no role. The fastest relevant scale is the millisecond of a spike; motor and
perceptual scales start at about 30 ms.

## What a unit of action is

- Lowest level: the submovement, one smooth bell-shaped speed pulse (Flash and Hogan 1985; Hogan and
  Sternad 2012). Its rate, about 2 to 3 per second, matches the refractory limit of 2 to 4 control
  selections per second. A unit lasts about 0.25 to 0.5 s.
- Rhythmic motion (walking, waving) is a second primitive class, the oscillation (Hogan and Sternad
  2012), at about 2 Hz for walking.
- Above that, observers mark fine events of about a second or a few seconds and coarse events of tens
  of seconds. A HumanML3D caption (2 to 10 s) describes this level.

## What it means for us

| choice         | biology suggests                                                                 | our measurement                                                             | reading                                                                                                               |
| -------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| frame rate     | voluntary motion up to about 10 to 12 Hz; tremor 8 to 12 Hz is not wanted        | A30-T2: f99 median 3.7 Hz; A30-T4/T5: 20 fps keeps 98% of clips within 1 cm | 20 fps is enough by measurement; 24 to 30 fps covers 12 Hz by Nyquist. 60 and 120 fps add jitter, not motion (A30-T5) |
| token length   | between the perceptual moment (about 100 ms) and the submovement (0.25 to 0.5 s) | A31: 100 ms tokens (arm D) beat 200 ms tokens (arm A)                       | 100 ms is 3 to 5 tokens per submovement; 50 ms would split below the perceptual scale                                 |
| token rate     | 5 Hz syllable analogy; 2 to 4 selections per s                                   | 10 tokens per s is best so far                                              | the tokens are finer than the control units, which leaves room for detail                                             |
| window         | 2 to 3 s subjective present                                                      | tokenizer window 3.2 s                                                      | already matches                                                                                                       |
| streaming step | feedback corrections at 50 to 100 ms; reaction about 150 to 250 ms (to verify)   | one token is 100 ms                                                         | a 100 ms step is within human correction time                                                                         |

## Experiments that follow from this (proposed, not run)

1. Measure submovements in our data: count speed minima per joint on the 60 fps train clips and report
   the distribution of their durations. If the median is 0.25 to 0.5 s, the unit above holds for
   HumanML3D. CPU only, under 30 min.
2. Token length at a fixed frame rate: 30 fps with 3 frames per token (100 ms) and 6 frames per token
   (200 ms), next to arm D (20 fps, 100 ms). This tests the 24 to 30 fps Nyquist reading.
3. Jitter control: low-pass the 60 fps data at 12 Hz, then train 60 fps with 6 frames per token
   (100 ms). If it matches 20 fps, the 60 fps loss in A31 was jitter only.
4. 120 fps: no source supports content above 30 Hz in body motion. Keep it only as a control.

## References

Author lists, volumes and pages were written from memory and are not checked. Check them before any
citation, even where the claim is marked checked.

- Pöppel E. A hierarchical model of temporal perception. Trends in Cognitive Sciences 1(2):56-61, 1997. DOI 10.1016/S1364-6613(97)01008-5. [to verify: full text not read]
- Pöppel E. Lost in time: a historical frame, elementary processing units and the 3-second window. Acta Neurobiologiae Experimentalis 64:295-301, 2004. [to verify]
- VanRullen R, Koch C. Is perception discrete or continuous? Trends in Cognitive Sciences 7(5):207-213, 2003. [checked: title and abstract]
- Pruszynski JA, Scott SH. Optimal feedback control and the long-latency stretch response. Experimental Brain Research 218:341-359, 2012. DOI 10.1007/s00221-012-3041-8. [to verify]
- McAuley JH, Marsden CD. Physiological and pathological tremors and rhythmic central motor control. Brain 123(8):1545-1567, 2000. [checked: claim]
- Lakie M, Vernooij CA, Osborne TM, Reynolds RF. The resonant component of human physiological hand tremor is altered by slow voluntary movements. Journal of Physiology 590:2471-2483, 2012 (PMC3424765). [checked: claim]
- Engel AK, Fries P. Beta-band oscillations, signalling the status quo? Current Opinion in Neurobiology 20(2):156-165, 2010. [checked]
- Ding N, Patel AD, Chen L, Butler H, Luo C, Poeppel D. Temporal modulations in speech and music. Neuroscience and Biobehavioral Reviews 81:181-187, 2017. DOI 10.1016/j.neubiorev.2017.02.011. [checked]
- Loram ID, van de Kamp C, Lakie M, Gollee H, Gawthrop PJ. Does the motor system need intermittent control? Exercise and Sport Sciences Reviews 42(3):117-125, 2014. [checked: claim]
- Gawthrop P, Loram I, Lakie M, Gollee H. Intermittent control: a computational theory of human control. Biological Cybernetics 104:31-51, 2011. [checked: title]
- Craik KJW. Theory of the human operator in control systems. British Journal of Psychology 38:56-61, 1947. [to verify: cited only]
- Doeringer JA, Hogan N. Intermittency in preplanned elbow movements persists in the absence of visual feedback. Journal of Neurophysiology 80:1787-1799, 1998. [to verify: rate from citing papers]
- Hogan N, Sternad D. Dynamic primitives of motor behavior. Biological Cybernetics 106:727-739, 2012. [checked]
- Flash T, Hogan N. The coordination of arm movements: an experimentally confirmed mathematical model. Journal of Neuroscience 5(7):1688-1703, 1985. DOI 10.1523/JNEUROSCI.05-07-01688.1985. [checked]
- Tudor-Locke C et al. How fast is fast enough? Walking cadence as a practical estimate of intensity in adults. British Journal of Sports Medicine 52:776-788, 2018 (PubMed 29858465). [checked]
- Zacks JM, Speer NK, Swallow KM, Braver TS, Reynolds JR. Event perception: a mind-brain perspective. Psychological Bulletin 133(2):273-293, 2007. [checked: theory; durations theoretical]
- Winter DA. Biomechanics and Motor Control of Human Movement. Wiley. 6 Hz gait cutoff. [to verify: second-hand]
- Bigand F et al. How fast is sign language? EUSIPCO 2021. [checked: title; already in references.md]

Search pages used: PMC5494357, PMC3536613, PMC3424765, PMC6029645, PMC5602591, PMC6565116,
dspace.mit.edu/handle/1721.1/109866, read.qxmd.com/read/28212857, link.springer.com/doi/10.1007/s00221-012-3041-8.
