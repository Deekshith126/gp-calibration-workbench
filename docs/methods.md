# How the calibration works

## Decide what is known in a simulation and on the bench

A simulator row contains operating controls $x$, a chosen parameter vector $\theta$, and a computed response. A bench row contains $x$, a measured response, and its observation standard deviation. Every calibration specimen shares one unknown $\theta$. Duplicating $\theta$ across the rows inside the likelihood enforces this assumption.

For fatigue, the response is $y=\log_{10} N$, where $N$ is cycles to failure. A difference of $0.1$ in this space corresponds to a life ratio of $10^{0.1}\approx1.26$. Specify noise and discrepancy on the same response scale. [CSV units and columns](using-your-data.md).

## Fit the residual GP using simulator rows

The emulator represents $f(x,\theta)=m(x,\theta)+g(x,\theta)$. A cheap stress–life model supplies the trend $m$. Compute the residuals $y_{\rm sim}-m$, standardize them on the training runs, and learn a Matérn-5/2 kernel. Each input has its own length scale on the unit box. The optimized amplitude and length scales stay fixed during calibration. This empirical-Bayes choice omits hyperparameter uncertainty.

The fitted GP returns a mean vector $\mu_\theta$ and a *joint* latent covariance $K_{g,\theta}$ at the requested points. The fixed training nugget stabilizes the simulator kernel solve. Test-specimen scatter enters later through the measurement model. To study the effect of the trend, run with `--mean constant` and compare the held-out predictions. [GP implementation](../src/benchcal/surrogate.py) · [Rasmussen and Williams, chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf).

## Write the bench likelihood

For a field specimen $i$ at operating conditions $x_i$, use

$$
y_i=f(x_i,\theta)+\delta(x_i)+\epsilon_i,\qquad \epsilon_i\sim\mathcal N(0,s_i^2).
$$

The discrepancy $\delta$ is a zero-mean GP over the operating controls. Its squared-exponential kernel uses fixed lengths $\ell_j$ on the scaled controls $u$. The amplitude $s_\delta$ has units of log10 cycles.

$$
K_\delta(i,j)=s_\delta^2\exp\left[-\tfrac12\sum_k
 \left(\frac{u_{ik}-u_{jk}}{\ell_k}\right)^2\right].
$$

For one trial $\theta$, build each emulator input as $[x_i,\theta]$ and evaluate

$$
C_\theta=K_{g,\theta}+K_\delta+\operatorname{diag}(s_i^2),\qquad
\log p(y\mid\theta)=-\tfrac12\left(r^\top C_\theta^{-1}r+\log|C_\theta|+n\log(2\pi)\right),
\quad r=y-\mu_\theta .
$$

Factor $C_\theta=LL^\top$ once. The quadratic term is $\|L^{-1}r\|^2$ and the log determinant is $2\sum_i\log L_{ii}$. Keep the determinant in the likelihood because emulator uncertainty can vary with $\theta$. The implementation uses triangular solves. [Likelihood and regression tests](../src/benchcal/calibration.py) · [Kennedy and O'Hagan, Bayesian calibration of computer models](https://doi.org/10.1111/1467-9868.00294).

**Why replicates matter.** Suppose $n$ specimens at one setting have independent scatter $s$ and share one model-bias term with standard deviation $d$. With an exact simulator, the variance of their average is $s^2/n+d^2$. Repeating that test narrows the scatter contribution. Learning the relative thermal and pressure effects needs tests at other load combinations. The suite checks this identity numerically. [Replicate test](../tests/test_calibration.py).

## Integrate over the physical parameters

Each parameter has a beta density on its bounded physical interval. With $u=(\theta-a)/(b-a)$, the log prior is the standard beta log density at $u$ minus $\log(b-a)$. The default Beta(2,2) prior gives each parameter more mass near the middle of its range. `--prior uniform` gives equal density across the interval.

The two-parameter example uses equal-volume midpoint cells. At each midpoint, add the log likelihood, log prior, and log cell volume. Normalize with log-sum-exp. The resulting entries are probability masses. The reported quantiles linearly interpolate the marginal CDF inside each cell. Check the change in physical units when the number of cells per axis doubles. Halving cell width in $d$ dimensions costs about $2^d$ times as many likelihood evaluations. [Grid posterior](../src/benchcal/inference.py).

The optional sampler proposes symmetric Gaussian steps in unit coordinates. Proposals outside the box are rejected. Adaptation adjusts step size during warmup and stops before retained sampling. Rejections repeat the previous state. Four independent chains report acceptance, rank-normalized folded split $\hat R$, and a batch-means Monte Carlo standard error (MCSE) for the mean. Check trace movement and agreement with the grid. Poor mixing or an MCSE large relative to the effect of interest calls for longer runs or a better proposal. The sampler accepts any parameter count, though narrow ridges and multiple modes can make random walks inefficient. [Sampler](../src/benchcal/sampling.py) · [Vehtari et al., improved $\hat R$](https://doi.org/10.1214/20-BA1221).

## Condition a forecast on the bench data

At fixed $\theta$, obtain emulator and discrepancy covariance blocks for observed controls $o$ and new controls $*$. Add specimen noise only to the observed block before conditioning. With $K$ denoting the combined *latent* emulator and discrepancy covariance,

$$
m_{*\mid o}=\mu_*+K_{*o}C_\theta^{-1}(y_o-\mu_o),\qquad
V_{*\mid o}=K_{**}-K_{*o}C_\theta^{-1}K_{o*}.
$$

For a future specimen, add its independent variance $s_*^2$ to the relevant diagonal. Integrating these conditional Gaussians over the grid gives a predictive mixture. Its pointwise failure probability at a target $N_0$ is

$$
P(N_*\leq N_0\mid y)=\sum_j w_j\,\Phi\left(
\frac{\log_{10}N_0-m_{*,j}}{\sqrt{V_{*,j}+s_*^2}}\right).
$$

The code inverts the mixture CDF to obtain its 5th, 50th, and 95th percentiles. Averaging the component percentiles gives a different result. Exponentiating a log-scale percentile preserves its rank. An arithmetic mean in cycles would require a separate lognormal-mixture calculation. The CSV intervals are pointwise. For a joint trajectory at several settings, use `Calibrator.conditional` at one sampled $\theta$ and draw the vector using its full covariance. [Predictive integration](../src/benchcal/prediction.py).

## Distinguish a good fit from identifiable parameters

A smoother mismatch can be explained by moving $\theta$, by changing $\delta$, or by both. In the case study, restraint and pressure factor affect the same stress amplitude. Crossing fast and slow ramps with high and low pressures makes their contributions easier to distinguish. The posterior correlation and the discrepancy sensitivity table quantify the remaining tradeoff. The experiment assumes known specimen scatter and fixed discrepancy length scales. Re-evaluate those assumptions when transferring the model. [Brynjarsdóttir and O'Hagan on model discrepancy](https://doi.org/10.1088/0266-5611/30/11/114007).

## Choose the next simulator runs

Generate candidate runs by Latin hypercube sampling in controls *and* calibration parameters. Select the point $i$ with largest emulator variance. Before choosing the next point, update the covariance using $K\leftarrow K-K_{:i}K_{i:}/K_{ii}$. The update assumes a pending noiseless simulator observation and fixed hyperparameters. Its covariance is independent of the future output value. This makes near-duplicate candidates less attractive.

This criterion reduces emulator uncertainty at the selected candidates. Designing a new *bench test* to identify $\theta$ needs a different objective, such as expected information gain. Exact GP training has cubic time and quadratic memory cost in simulator count. The dense calibration solve scales cubically in the number of observations per likelihood evaluation. The example targets modest data sets where a full covariance is practical. [Batch selection](../src/benchcal/design.py) · [Sandia Dakota user manual, calibration and experimental design](https://www.sandia.gov/app/uploads/sites/241/2023/03/Users-6.16.0.pdf).
