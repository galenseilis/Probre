# 15. References

This page lists sources relevant to the algorithms and concepts used by Probre.
Only references that correspond to real, published work are included. Where
Probre uses a descriptive implementation name rather than a standard literature
term, that is noted explicitly.

## Probability and smoothing

- Pierre-Simon Laplace. *Essai philosophique sur les probabilités*. 1814.
  (Early source for additive/Laplace smoothing.)
- Christopher D. Manning and Hinrich Schütze. *Foundations of Statistical
  Natural Language Processing*. MIT Press, 1999. (Smoothing, n-gram language
  models, and probabilistic modeling foundations.)

## Finite automata, probabilistic automata, and HMM-related algorithms

- A. J. Viterbi. "Error Bounds for Convolutional Codes and an Asymptotically
  Optimum Decoding Algorithm." *IEEE Transactions on Information Theory*,
  13(2):260–269, 1967. (Viterbi decoding.)
- L. E. Baum, T. Petrie, G. Soules, and N. Weiss. "A Maximization Technique
  Occurring in the Statistical Analysis of Probabilistic Functions of Markov
  Chains." *The Annals of Mathematical Statistics*, 41(1):164–171, 1970.
  (Baum-Welch / EM for HMM-like models.)
- L. R. Rabiner. "A Tutorial on Hidden Markov Models and Selected Applications
  in Speech Recognition." *Proceedings of the IEEE*, 77(2):257–286, 1989.
  (Forward-backward, Baum-Welch, Viterbi tutorial.)
- Richard Durbin, Sean R. Eddy, Anders Krogh, and Graeme Mitchison.
  *Biological Sequence Analysis: Probabilistic Models of Proteins and Nucleic
  Acids*. Cambridge University Press, 1998. (Forward/backward/Viterbi and
  probabilistic sequence models.)
- Ken Thompson. "Programming Techniques: Regular Expression Search Algorithm."
  *Communications of the ACM*, 11(6):419–422, 1968. (Regex-to-automaton
  construction lineage; Probre uses a direct AST-to-PFA compiler for its
  supported subset.)

## EM

- A. P. Dempster, N. M. Laird, and D. B. Rubin. "Maximum Likelihood from
  Incomplete Data via the EM Algorithm." *Journal of the Royal Statistical
  Society. Series B (Methodological)*, 39(1):1–38, 1977.

## Variable-order Markov / sequence prediction

- J. G. Cleary and I. H. Witten. "Data Compression Using Adaptive Coding and
  Partial String Matching." *IEEE Transactions on Communications*,
  32(4):396–402, 1984. (PPM, variable-context backoff family.)
- Dana Ron, Yoram Singer, and Naftali Tishby. "The Power of Amnesia: Learning
  Probabilistic Automata with Variable Memory Length." *Machine Learning*,
  25:117–149, 1996.
- Ron Begleiter, Ran El-Yaniv, and Golan Yona. "On Prediction Using Variable
  Order Markov Models." *Journal of Machine Learning Research*, 5:385–421, 2004.
  (Survey/comparison of variable-order Markov predictors, including PST/PPM/CTW.)

## Factorized field models (terminology note)

Probre's `SlotModel` is a **descriptive implementation name** for a simple
factorized model over named regex capture groups: each named field is modeled
by an independent categorical distribution, and string probability is the
product of field probabilities. This is not presented as a standard named model
class in the literature under the term "slot model". Related standard ideas
include factorized/naive-Bayes-style independence assumptions:

- Richard O. Duda, Peter E. Hart, and David G. Stork. *Pattern Classification*
  (2nd ed.). Wiley, 2001. (Naive Bayes / conditional independence models.)
- Judea Pearl. *Probabilistic Reasoning in Intelligent Systems*. Morgan
  Kaufmann, 1988. (Bayesian networks / factorization of joint distributions.)

## Project-specific terminology

The following terms are used as Probre implementation names and should be read
as such unless mapped to a cited concept above:

- **AST backend / ProbabilisticRegex** — Probre's tree-structured regex
  parameterization with count-based fitting.
- **SlotModel / slot-factorized model** — independent categorical model over
  named capture groups.
- **HybridModel** — mixture of a regex/PFA component and a VOMM component.
