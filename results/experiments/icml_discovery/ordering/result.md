# When two multivariate scores prefer the wrong peak forecast

A forecast can have lower expected energy and variogram scores than another forecast, have exactly the same marginals at every time, and select the wrong protective action. The difference in expected cost can remain fixed as the trajectory gets longer. This result compares two imperfect forecasts. It is consistent with strict propriety of the energy score.

## Example

Let a = 3/4. The first eight readings are (0, U, 0, V, 0, W, 0, a). The final n = T − 8 readings are independent fair draws from {0, a}, independent of the first eight. In the true law P, U and V are independent fair bits and W equals their exclusive OR. In forecast Q, W is the opposite bit. Forecast R keeps the true first eight readings but makes the first two random background readings identical. Each forecast has exactly the right univariate distributions. Q also has every bivariate distribution right.

The peak and largest absolute change both equal 1 if any of the three bits equals 1. Otherwise both equal a. The event has probability 3/4 under P and R and probability 1 under Q. Consider a protective action which costs 7/8 and prevents a loss of 1 in the event. Forecast R recommends no action, which is optimal. Forecast Q recommends action. The expected regret is 1/8. This action is a mathematical example, with no assumed costs or treatment effects for hospitals.

The excess expected CRPS for each of the two targets is the integrated squared CDF difference. For Q it equals (1 − a)/16 = 1/64 and for R it equals zero. The order-one variogram score averages the squared error of the predicted absolute difference over unordered pairs. Its excess equals zero for Q and a² / [4 binom(T,2)] for R. Only one pair contributes under R.

## Proof for the energy score

Divide Euclidean distance by √T, which leaves the ranking unchanged. For forecast F the excess over truth is E d(X,Y) − E d(X,X′)/2 − E d(Y,Y′)/2, with mutually independent samples X and X′ from F and Y and Y′ from P. Write f(j) = E √[(a²D + j)/T] for D distributed as Binomial(n, 1/2). Within each parity class the Hamming distance between triples is 0 or 2 with probabilities 1/4 and 3/4. Across classes it is 1 or 3 with probabilities 3/4 and 1/4. The excess for Q is therefore

    [−f(0) + 3f(1) − 3f(2) + f(3)] / 4.

For R, put g(j) = E √[(a²(D′ + j) + H)/T], where D′ is Binomial(n−2, 1/2) and H independently equals 0 or 2 with probabilities 1/4 and 3/4. In the two background positions that differ between laws, two independent draws under P disagree in 0, 1 or 2 places with probabilities 1/4, 1/2 and 1/4. The cross-law distance has the same probabilities. Two independent draws under R disagree in either 0 or 2 places with equal probability. Hence the excess for R is

    [−g(0) + 2g(1) − g(2)] / 8.

At T = 48 the excesses are 0.00002579 for Q and 0.00003290 for R. Thus both scores favour Q. Every nonnegative weighted sum with at least one positive weight also favours Q.

More generally, on the event that the binomial count lies between one quarter and three quarters of its number of trials, the third finite difference in f has order T⁻³. This follows by integrating the third derivative of the square root over a unit cube and retaining the factor 1/√T. The analogous second difference for g has order T⁻² with the opposite sign. Counts outside the central interval have exponentially small probability, and the original finite differences are bounded. Both expressions are nonnegative by concavity and the sign of the third derivative. Consequently, the energy score prefers Q for all sufficiently large T. Even the unnormalised excess energy of Q goes to zero, at rate T⁻⁵ᐟ².

## Scope of the result

The construction keeps the loss of the decision fixed as both score differences vanish. It rules out a bound on this regret solely in terms of excess energy and variogram scores that vanishes uniformly over T. A ranking reversal between two imperfect forecasts does not imply failure of either score to elicit its own target. CRPS for a transformed forecast is proper for the distribution of that transformation. An improvement averaged across transformations does not imply an improvement for every cost or for every decision.

For a positive bound, suppose every action loss is an absolutely continuous function of one scalar target Z with derivative of L² norm at most L over the support interval. Integration by parts and Cauchy–Schwarz bound the difference of expected losses for P and F by L times the square root of the excess expected CRPS of Z. Applying this bound to the two optimal actions bounds regret by twice that amount. This bound also applies to the two-point example because one may linearly interpolate each action loss between a and 1. An arbitrary discontinuous threshold on a continuous distribution requires additional assumptions or direct scoring of the event. None of these bounds treat peak height as sufficient for a timed discharge.

[Calculation](reversal.py) and [numerical values](ordering.csv). Enumeration of all paths and all pairs of paths at T = 10, 11 and 12 checks the formulae to absolute tolerance 2 × 10⁻¹⁵.
