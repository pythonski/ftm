Technical write-up

A mathematical description of the model for technical readers, especially those with a background in economics. An effort is yet to be made to make some of it more accessible to people with a strong mathematical background but who have never seen a CES production function before (comments on the readability of those sections would be welcome!)

Effective compute

The centrepiece of the model is the stock of effective compute, denoted by $$C(t)$$, which captures the total computational power available at time $$t$$. It is defined as the product of two components: the total physical number of floating-point operations per second (FLOP/s), represented by $$Q(t)$$, and a software efficiency multiplier $$S(t)$$:, which captures the total computational power available at time . It is defined as the product of two components: the total physical number of floating-point operations per second (FLOP/s), represented by , and a software efficiency multiplier :

$$C(t)=S(t)\times Q(t).$$

The multiplier $$S(t)$$ accounts for improvements in algorithmic efficiency over time. Indeed, as modern algorithms become more powerful, each raw FLOP achieves more than it could in the past. To capture this effect, we measure software efficiency relative to a 2020 baseline; specifically, we define one eFLOP as the amount of useful computation that a single FLOP from the year 2025 could perform. Thus, $$S(t)$$ tells us how many eFLOPs can be extracted from each current FLOP at time $$t$$. accounts for improvements in algorithmic efficiency over time. Indeed, as modern algorithms become more powerful, each raw FLOP achieves more than it could in the past. To capture this effect, we measure software efficiency relative to a 2020 baseline; specifically, we define one eFLOP as the amount of useful computation that a single FLOP from the year 2025 could perform. Thus,  tells us how many eFLOPs can be extracted from each current FLOP at time .

Hardware improvements such as smaller transistors and more advanced chip designs, analogously represented by an efficiency multiplier $$H(t)$$, also increase $$Q(t)$$. However, unlike software improvements, the gains from hardware take longer to materialize, often lagging by several years due to engineering and manufacturing constraints. Moreover, hardware efficiency gains benefit only newly manufactured chips, whereas software improvements raise performance across the entire computing base. As a result, if we assume that, at any given time, a fraction $$F_Q$$ of global output (GWP) is invested in physical compute, and that compute capital depreciates at a constant rate $$\delta_Q$$, the evolution of total physical compute is governed by the differential equation, also increase . However, unlike software improvements, the gains from hardware take longer to materialize, often lagging by several years due to engineering and manufacturing constraints. Moreover, hardware efficiency gains benefit only newly manufactured chips, whereas software improvements raise performance across the entire computing base. As a result, if we assume that, at any given time, a fraction  of global output (GWP) is invested in physical compute, and that compute capital depreciates at a constant rate , the evolution of total physical compute is governed by the differential equation

$$\dot Q(t) = F_Q  \text{ GWP}(t) \times H(t - d_H) - \delta_Q Q(t) $$

where $$d_H$$ denotes the delay between investment and the deployment of new hardware. denotes the delay between investment and the deployment of new hardware.

Training compute

A fraction of effective compute, denoted $$C_T(t)$$, is allocated to training the largest AI system at time $$t$$. AI training refers to the computationally intensive process by which models acquire their capabilities through iterative parameter updates—often involving trillions of parameters—based on large-scale training data. While the training process demands substantial resources, its outputs are non-rival: once a model is trained, its parameters can be copied and deployed across many instances at negligible cost. This property parallels traditional R&D-based growth models, where up-front investments yield reusable technological advances., is allocated to training the largest AI system at time . AI training refers to the computationally intensive process by which models acquire their capabilities through iterative parameter updates—often involving trillions of parameters—based on large-scale training data. While the training process demands substantial resources, its outputs are non-rival: once a model is trained, its parameters can be copied and deployed across many instances at negligible cost. This property parallels traditional R&D-based growth models, where up-front investments yield reusable technological advances.

This formulation assumes a continuous training process, where compute is incrementally added to the current frontier system over time, rather than being deployed in isolated, discrete runs. 

Automation frontier 

We represent the general economy producing goods and services as a discrete set of purely cognitive tasks. Each task $$i=1,...,N_G$$ has an associated compute threshold $$\tau_{\text{G}}(i)$$, which defines the minimum amount of compute required to automate it. A task becomes automatable precisely when the size of the largest training run, denoted $$T(t)$$, exceeds this threshold. This gives rise to the automation frontier: has an associated compute threshold , which defines the minimum amount of compute required to automate it. A task becomes automatable precisely when the size of the largest training run, denoted , exceeds this threshold. This gives rise to the automation frontier:

$$ A(t)=\max\left\{i \ : \ \tau_{\text{G}}(i)<C_T(t)\right\}$$

The threshold curve $$\tau_{\text{G}}(p)$$ is defined for every task percentile $$p \in (0,1]$$.  The next section explains how this curve is obtained, using METR’s time horizons report. Furthermore, we treat the AI R&D sector (both for software and hardware) as a parallel set of research tasks with its own thresholds, which are similarly computed.

Compute requirements from METR horizons

First of all, we get a definition of X% time horizons:
The X% percent time horizon is how far into the future a system can plan or handle temporal dependencies such that it succeeds on at least X out of 100 appropriately designed tasks with that horizon, under a fixed evaluation protocol and resource budget.
For now, we focus on the software time horizon, but later we can aggregate from other domains to get a single, unified view (using the extended version of METR report).
Let $$\eta(t) \equiv \log_{10} E(t)$$, where $$E(t)$$ is effective compute available at time $$t$$, and let the instantaneous OOM growth rate be

$$r_E(t) \equiv \dot{\eta}(t) = \frac{d}{dt}\log_{10}E(t).$$

We work directly in compute space. Define a compute space horizon schedule $$T_H^{E}(\eta)$$ by

$$\frac{d}{d\eta}\log_{2} H(E) = \frac{1}{T_H^{E}(\eta)}, \qquad \eta \equiv \log_{10}E.$$

Assume an exponential schedule in compute space

$$T_H^{E}(\eta) = T_{0,E},\exp!\bigl(\gamma_E(\eta-\eta_p)\bigr),$$

with $$\eta_p \equiv \log_{10}E(t_p)$$ and where $$t_p$$ is the present. Then

$$\log_{2}\frac{H(E)}{H(t_p)} = \int_{\eta_p}^{\eta}\frac{d\xi}{T_H^{E}(\xi)}=\begin{cases}\dfrac{1 - e^{-\gamma_E(\eta-\eta_p)}}{\gamma_E T_{0,E}}, & \gamma_E \ne 0,\[8pt]\dfrac{\eta-\eta_p}{T_{0,E}}, & \gamma_E = 0,\end{cases}$$

hence

$$H(E) = H(t_p)2^{\frac{1 - e^{-\gamma_E(\eta-\eta_p)}}{\gamma_E T_{0,E}}} \quad (\gamma_E \ne 0),\qquad H(E) = H(t_p)2^{(\eta-\eta_p)/T_{0,E}} \quad (\gamma_E = 0).$$

Growth types now depend on $$\gamma_E$$: exponential for $$\gamma_E=0$$, superexponential for $$\gamma_E<0$$, subexponential for $$\gamma_E>0$$. In the subexponential regime, even with infinite compute the function is bounded by

$$H_{\max} = H(t_p)2^{N_\infty}=\begin{cases}H(t_p)2^{1/(\gamma_E T_{0,E})}, &\gamma_E>0,\[6pt]\infty, & \gamma_E \le 0.\end{cases}$$

Therefore in this regime, it is possible to intuitively pick a maximum value for the time horizons to bound AI future capabilities and work out the corresponding $$\gamma_E$$ by inverting this relationship.

Let's anchor compute space parameters to calendar data. Let the calendar schedule be $$T_H(t) = T_0 e^{\gamma(t-t_p)}$$ and write $$r_0 \equiv r_E(t_p)$$ in OOM per year and $$r_1 \equiv \dot r_E(t_p)$$ in OOM per year squared. Matching at the present gives

$$T_{0,E} = T_0 r_0,\qquad\boxed{\gamma_E = \frac{\gamma}{r_0} + \frac{r_1}{r_0^{2}}}.$$

If $$r_E(t)$$ is locally flat, set $$r_1=0$$ so $$\gamma_E \approx \gamma/r_0$$. If in addition $$\gamma=0$$, then $$\gamma_E \approx 0$$ and horizon doublings per OOM are constant at $$1/T_{0,E}$$.

Let’s calibrate the doubling times and present horizons for generic economic tasks. The plan is simple: we take the extended METR report, divide it into capabilities categories (software, agentic skills/computer use, math capabilities, science), assign weights to each depending on their importance in the economy, and aggregate. Note that we consider 50% horizons, since these are the most reliable data; ideally we would use 80% or higher, but it is what it is. At worst, you double the runtime requirements because on average you need two att

I use the following weights, but we can debate this endlessly: software 0.40, agentic computer use 0.35, scientific QA 0.15, math 0.05, competitive programming 0.05. (Note: we could actually create the R&D requirements using the very same process, but choosing different weights here; e.g. more space to math and science and less to computer use).
First we set doubling times $$T_{0,d}$$ and present horizons $$H_{50,d}(t_p)$$ in minutes:
Software, METR HRS (original):

$$T_{0,\text{soft}} = 7\ \text{months},\qquad H_{50,\text{soft}}(t_p) = 137.$$
Agentic computer use, from OSWorld and WebArena panels:

$$T_{0,\text{OSW}} \approx 4\ \text{months},\quad H_{50,\text{OSW}}(t_p)\approx 25; T_{0,\text{WA}} \approx 5\ \text{months},\quad H_{50,\text{WA}}(t_p)\approx 18.$$


Since they refer to the same capabilities, we collapse them to one agentic bucket by equal mixing:

$$H_{50,\text{agentic}}(t_p)=\sqrt{H_{50,\text{OSW}}(t_p),H_{50,\text{WA}}(t_p)} =\sqrt{25\cdot 18}\approx 21.21,$$
$$\frac{1}{T_{0,\text{agentic}}} =\frac{1}{2}\left(\frac{1}{4}+\frac{1}{5}\right) =0.225 \quad\Rightarrow\quad T_{0,\text{agentic}}\approx 4.44\ \text{months}.$$
Scientific QA, GPQA Diamond panel:

$$T_{0,\text{sciQA}}\approx 2.5\ \text{months},\qquad H_{50,\text{sciQA}}(t_p)\approx 200.$$
MATH panel (might aggregate with AIME):

$$T_{0,\text{math}}\approx 6\ \text{months},\qquad H_{50,\text{math}}(t_p)\approx 60.$$
Competitive programming, LiveCodeBench panel (might not keep this in the end):

$$T_{0,\text{comp}}\approx 6.5\ \text{months},\qquad H_{50,\text{comp}}(t_p)\approx 80.$$
Now we use a weighted geometric mean of levels with the weights $$w_d$$ defined above:

$$\log H_{50,\text{econ}}(t_p)=\sum_d w_d \log H_{50,d}(t_p).$$

Plugging in the numbers we get about 70.5 minutes. Using a weighted harmonic mean of doubling times

$$\frac{1}{T_{0,\text{econ}}}=\sum_d \frac{w_d}{T_{0,d}}.$$

we get

$$T_{0,\text{econ}}\approx \frac{1}{0.212}\approx 4.72\ \text{months}.$$

This leads to:

$$\boxed{ H_{50,\text{soft}}(t_p)=137\ \text{min},\quad T_{0,\text{soft}}=7\ \text{mo} }$$
$$\boxed{ H_{50,\text{econ}}(t_p)\approx 70.5\ \text{min},\quad T_{0,\text{econ}}\approx 4.72\ \text{mo} }$$
The other thing we need as an anchor is what is the % of automation given by AI right, which then corresponds to the 70.5 min-ish time horizon. Use a simple identity for the automated share of economy wide hours:
$$A_{\text{today}} \approx s_K \times u_K \times g,$$
where:
$$s_K$$ = share of employment in knowledge intensive services,
$$u_K$$ = share of knowledge workers using AI at work,
$$g$$ = average time saved on tasks where AI is used.
Inputs from high quality sources:
Knowledge intensive services account for roughly 42.6 percent of employment in the euro area, a good proxy for advanced economies. (Trading Economics)


Around 75 percent of knowledge workers report using AI at work. This is a worker level survey, not firm adoption. (Microsoft)


Field experiments consistently find about 10 to 20 percent productivity gains in real jobs today. Examples: customer support RCT at scale shows 14 percent more issues resolved per hour, and consultant tasks finish about 12 percent more work 25 percent faster. For coding tasks, lab RCTs show larger gains, but those are not economy wide. (NBER)


Plugging in midpoints:
$$A_{\text{today}} \approx 0.426 \times 0.75 \times 0.14 \approx 0.045 \ \text{or} \ 4.5\%.$$
This implies roughly one in twenty work hours are executed faster or entirely by AI, averaged across the whole economy.
Conservative and aggressive bounds using the evidence:
If we replace $$u_K$$ with a broader workplace uptake range of 20 to 40 percent of workers using AI (Fed review), while keeping the same $$s_K$$ and $$g$$, we get about 2 to 6 percent.
Using the upper end of measured time savings in office tasks, 20 percent, yields the top of that band. Using 12 percent yields the bottom.


Once the horizon function is in place, we only need a mapping between time horizons and % of automated tasks under that horizon. The question is: how many tasks have a given time horizon? Once we build this histogram we’re cooking.
There are many possible choices here, also depending on whether we want to introduce additional parameters for the shape of the curve. I think a reasonable choice is a normal distribution: there are few useful tasks with very low or very high horizons, most of the value probably is around a horizon that corresponds to roughly one workday or a work week (or the length of the average “project” in a white collar job, which would be a few months long?).
Note: the normal distribution is convenient but I do think a better distribution would be skewed to the left, with a thinner tail to the right for long-horizon tasks (assume H(%=100) is a human lifetime, ~80 years; very few tasks have a horizon that are measured in years, while there’s quite a few tasks I can think of that are measured in mere minutes). This would be something like a beta distribution, but it does require calibrating more parameters (at least one for the size of the tails and one for the “mode” horizon).
The easiest thing would be to just set a linear log density, but I don’t think it makes sense for tasks to be equally distributed in terms of log horizon (so that each doubling automates the same share of tasks).
Anyway, a recap of how you build a Beta: first, we define
$$y \equiv \log_{2} H,\quad y_{\text{today}} \equiv \log_{2} H_{\text{today}},\quad y_{100} \equiv \log_{2} H_{100},\quad Z \equiv y_{100} - y_{\text{today}} = \log_{2}\Big(\tfrac{H_{100}}{H_{\text{today}}}\Big).$$
Then we normalize to the unit interval:
$$u(H) \equiv \mathrm{clip}\left(\frac{y - y_{\text{today}}}{Z},,0,,1\right) = \mathrm{clip}\left(\frac{\log_{2}(H/H_{\text{today}})}{\log_{2}(H_{100}/H_{\text{today}})},0,,1\right).$$
Finally, we choose a “mode” horizon and a “tail” parameter and normalize
$$u_{\text{mode}} \equiv \frac{\log_{2}(H_{\text{mode}}/H_{\text{today}})}{Z} \in (0,1)\qquad \kappa>2$$
so that we get the distribution’s parameters
$$a = 1+u_\text{mode}(\kappa-2), \quad b=1+(1-u_\text{mode})(\kappa-2)$$
This gives us the automation map:
$$A(H) = A_{\text{today}} + \big(1 - A_{\text{today}}\big),I_{u(H)}(a,b),$$
where $$I_{u}(a,b)$$ is the regularized incomplete Beta CDF. This guarantees
$$A(H_{\text{today}})=A_{\text{today}},\qquad A(H_{100})=1.$$

Training-inference trade-off 

Even when a task is, in principle, within reach of current training capabilities, its practical automation also hinges on the cost of operating the resulting model. To capture this distinction, we assign every task $$i$$ a {runtime cost} $$\iota(i)$$, measured in FLOP/s. Its reciprocal, $$\bar \eta(i)=\iota^{-1}(i)$$, represents the task’s {execution efficiency}: given a fixed compute budget, $$\bar\eta(i)$$ tells us how long a trained system can be run on task $$i$$ before exhausting that budget.  a {runtime cost} , measured in FLOP/s. Its reciprocal, , represents the task’s {execution efficiency}: given a fixed compute budget,  tells us how long a trained system can be run on task  before exhausting that budget. 

In many cases, developers can trade training-time compute for lower inference efficiency—for instance, by using larger reasoning models that generalise well but run more slowly at test time. We incorporate this trade-off with the following rule: a task with threshold $$\tau(i)$$ is deemed practically automatable at time $$t$$ whenever its training requirement is within $$N$$ orders of magnitude of the current automation frontier, i.e.\ when $$\tau(i)/T(t)<N$$. In that regime, the effective efficiency is scaled down according to is deemed practically automatable at time  whenever its training requirement is within  orders of magnitude of the current automation frontier, i.e.\ when . In that regime, the effective efficiency is scaled down according to

$$\eta(i) \;=\; \bar\eta(i)\!\left(\frac{T(t)}{\tau(i)}\right)^{\delta},$$

where $$\delta>0$$ is an elasticity parameter that quantifies how steeply efficiency falls as one approaches the compute frontier. is an elasticity parameter that quantifies how steeply efficiency falls as one approaches the compute frontier.

We can derive runtime FLOP/s from the training threshold using the scaling law and the compute–data–size relation. Let a task with percentile $$p$$ require training compute $$\tau(p)$$ FLOP. Under a Chinchilla-type optimum,
$$C_{\text{train}}=\tau=6\,N\,D,\quad D_{*}(\tau)=k\,\tau^{\theta},\quad N_{*}(\tau)=\frac{\tau}{6\,D_{*}(\tau)}=\frac{1}{6k}\,\tau^{\,1-\theta}.$$

For a decoder-only transformer with KV cache, an accurate, compact parameterization is

$$\text{FLOP per token} \equiv \phi(N,L)=a_{\text{ff}}\,N \;+\; a_{\text{att}}\,N\,\frac{L}{L_{0}},$$
where $$L$$ is effective context length, $$L_{0}$$ is a reference length, and $$ta_{\text{ff}},a_{\text{att}}$$ are architecture constants that fold in layer widths, heads, and matmul factors (most of this stuff comes from All the Transformer Math You Need to Know | How To Scale Your Model). Plug in the compute-optimal size:
$$\phi_*(\tau,L)=\phi\big(N_{*}(\tau),L\big) = \Big(a_{\text{ff}}+a_{\text{att}}\tfrac{L}{L_{0}}\Big)\,\frac{1}{6k}\,\tau^{\,1-\theta}.$$
We can even add a MoE adjustment: if only a fraction of parameters are active per token, we replace $$N$$ by $$f_{\text{act}}\,N.$$
Let the task require throughput $$r$$ tokens per second per served unit, a fan-out $$u$$ served units in parallel, and a chain-of-thought expansion factor $$m$$ tokens emitted per semantic token. Then required runtime compute is
$$\iota\big(\tau,L,r,u,m\big) \;=\; u\,r\,m\;\phi_*(\tau,L) \;=\; u\,r\,m\;\Big(a_{\text{ff}}+a_{\text{att}}\tfrac{L}{L_{0}}\Big)\,\frac{1}{6k}\,\tau^{\,1-\theta}.$$

We can roughly calibrate all these parameters using standard transformers, but the bulk of the scaling will come from the $$\tau^{1-\theta}$$ factor (everything else merely adjusts the OOM).

One point is in order: since this is calibrated using modern models, there might be significant differences if the architectures are significantly modified at some point. So, at best this is an upper bound on the amount of required compute (assuming future architectures would be at least as cheap to run, otherwise why the hell would you build them?)

For a basic calibration, we take $$a_{\text{ff}}=2$$, $$a_{\text{att}}=0.5$$, $$L_0=2048$$, $$L=8192$$, $$r=20$$ tok per second, $$u=64$$, $$m=1$$ (can vary for reasoning models), $$f_{\text{act}}=1$$.

Production of goods and services

At each date, we allocate total resources—compute $$C(t)$$, labour $$L(t)$$, and capital $$K(t)$$—across three sectors: the production of goods and services, software R&D, and hardware R&D. We now describe the first of these, using fractions $$C_G$$, $$L_G$$, and $$K_G$$ of total compute, labour, and capital respectively., labour , and capital —across three sectors: the production of goods and services, software R&D, and hardware R&D. We now describe the first of these, using fractions , , and  of total compute, labour, and capital respectively.

Within the goods sector, each cognitive task $$i \in [0,1]$$ may be performed either by human labour or by AI systems, depending on whether it is automatable at time $$t$$. Tasks beyond the current automation frontier, $$i > A_G(t)$$, require human input only, so $$T_{G,i} = L_{G,i}$$. For tasks at or below the frontier, $$i \le A_G(t)$$, compute can substitute for human time, so we define the total effective input as may be performed either by human labour or by AI systems, depending on whether it is automatable at time . Tasks beyond the current automation frontier, , require human input only, so . For tasks at or below the frontier, , compute can substitute for human time, so we define the total effective input as

$$T_{G,i}(t) = L_{G,i}(t) + \eta(i)\, C_{G,i}(t),$$

where $$\eta(i,t)$$ translates the compute allocated to task $$i$$ into an equivalent number of human work-hours. translates the compute allocated to task  into an equivalent number of human work-hours.

The total cognitive input $$\mathcal C_G$$ used in the production of goods is then aggregated across tasks via a CES function: used in the production of goods is then aggregated across tasks via a CES function:

$$\mathcal C_G(t) = \left[\beta_{G,0} \ {C_{G,0}^{\psi_G}}(t) + \sum_{i=1}^{N_G}\beta_{G,i} \ {T_{G,i}^{\psi_G}}(t)\right]^{\frac{1}{\psi_G}},$$

where $$\psi_G$$ is the substitution parameter and $$\beta_{G,i}$$ are task-specific weights. Note that the term $$i = 0$$, representing non-AI compute requirements, is treated separately to account for essential computational activities that cannot be replaced or optimized by AI. This includes, for example, compute used for basic IT infrastructure such as cloud services and operating systems that support the broader economy  but are not themselves cognitive tasks. is the substitution parameter and  are task-specific weights. Note that the term , representing non-AI compute requirements, is treated separately to account for essential computational activities that cannot be replaced or optimized by AI. This includes, for example, compute used for basic IT infrastructure such as cloud services and operating systems that support the broader economy  but are not themselves cognitive tasks.

Finally, the Gross World Product is calculated using a top-level CES function that combines physical capital and cognitive input:

$$\text{GWP}(t) = \text{TFP}(t) \cdot \left[\alpha_G \cdot {K_G^{\rho_G}}(t) + (1 - \alpha_G) \cdot {\mathcal C_G^{\rho_G}}(t)\right]^{\frac{1}{\rho_G}}$$

with an overall multiplier, the Total Factor Productivity, that represents general non-AI improvements in the economy, both capital and labour-biased.

R&D production

The R&D sector—comprising both hardware and software research—operates under a structure analogous to the production sector. However, the inputs differ. In hardware R&D, the capital input refers to specialized physical equipment (e.g. precision machines needed for EUV lithography), while in software R&D, the role of capital is played by the existing compute stock $$Q(t)$$ used for experimentation. By tracking both sectors separately, we account for how investments in compute and researcher time translate into advances in hardware efficiency $$H(t)$$ and software efficiency $$S(t)$$, thus accelerating the broader automation frontier. used for experimentation. By tracking both sectors separately, we account for how investments in compute and researcher time translate into advances in hardware efficiency  and software efficiency , thus accelerating the broader automation frontier.

Let $$K_H(t)$$ denote the capital allocated to hardware R&D, and let $$\mathcal{C}_H(t)$$ represent the cognitive input to hardware research, formed as a CES aggregation of researcher hours $$\{L_{H,i}(t)\}$$ and inference compute $$\{C_{H,i}(t)\}$$: denote the capital allocated to hardware R&D, and let  represent the cognitive input to hardware research, formed as a CES aggregation of researcher hours  and inference compute :

$$\mathcal{C}_H(t)=\left(\beta_{R,i}C_{H,0}^{\psi_R}+\sum_{i=1}^{N} \beta_{R,i} \,T_{H,i}(t)^{\psi_R} \right)^{\frac{1}{\psi_R}},\ \ \ T_{H,i}(t) = L_{H,i}(t) + \eta_{R,i}(t) \, C_{H,i}(t),$$

where $$\eta_{R,i}(t)$$ captures the efficiency with which compute substitutes for human effort in research task $$i$$.  captures the efficiency with which compute substitutes for human effort in research task . 

The output of the hardware R&D sector is the flow of innovations—such as improved chip architectures, smaller process nodes, and better yields—denoted by $$R_H(t)$$, and given by a CES function over capital and cognitive input:, and given by a CES function over capital and cognitive input:

$$R_H(t) = \mathrm{TFP}(t) \left[ \alpha_H  K_H(t)^{\rho_H} + (1 - \alpha_H)  \mathcal C_H(t)^{\rho_H}\right]^{\frac{1}{\rho_H}}.$$

Note that hardware and software R&D share the same structural parameters $$\psi_R$$$$\psi_R$$
Software R&D follows the same structure, but replaces the physical capital term with the hardware compute stock $$Q(t)$$—that is, the total pool of raw compute available for experimentation—raised to an exponent $$\zeta<0$$, which captures diminishing returns due to “stepping-on-toes” effects as compute becomes increasingly abundant. The cognitive input to software R&D is $$Q_\exp(t)$$—that is, the total pool of raw compute available for experimentation—raised to an exponent , which captures diminishing returns due to “stepping-on-toes” effects as compute becomes increasingly abundant. The cognitive input to software R&D is

$$\mathcal{C}_S(t)=\left(\sum_{i=0}^{N} \beta_{R,i} \, T_{S,i}(t)^{\psi_R} \right)^{1/\psi_R},\ \ \ T_{S,i}(t) = L_{S,i}(t) + \eta_{R,i}(t) \, C_{S,i}(t),$$

so that the resulting flow of algorithmic and architectural innovations is then

$$R_S(t) = \mathrm{TFP}(t)  \left[ \alpha_S Q_\exp(t)^{\zeta\rho_S} + (1 - \alpha_S)  \mathcal{C}_S(t)^{\rho_S}\right]^{\frac{1}{\rho_S}}.$$

In every period, the R&D outputs $$R_H(t)$$ and $$R_S(t)$$ accumulate into separate knowledge stocks: and  accumulate into separate knowledge stocks:

$$Q_H(t) = \int_{-\infty}^{t} \left[R_H(u)\right]^\lambda du,\ \ \ Q_S(t) = \int_{-\infty}^{t}  \left[R_S(u)\right]^\lambda du, \ \ \ \lambda \in (0,1)$$

where $$\lambda$$ introduces diminishing marginal returns due to cumulative knowledge overlap. introduces diminishing marginal returns due to cumulative knowledge overlap.

Cumulative research output

Following Jones' framework, we let the instantaneous growth rates of hardware and software efficiency be proportional to the growth rates of their respective knowledge stocks:

$$g_H(t) = r_H g_{Q_H}(t), \quad g_S(t)=r_S g_{Q_S}(t)$$

To reflect physical and theoretical limits on both hardware and software, we impose hard ceilings $$U_H$$ and $$U_S$$ on $$H(t)$$ and $$S(t)$$ respectively. Let $$H_0$$ and $$S_0$$ denote their initial values. We introduce penalty factors that shrink as the respective efficiency approaches its ceiling: and  on  and  respectively. Let  and  denote their initial values. We introduce penalty factors that shrink as the respective efficiency approaches its ceiling:

$$P_H(t) = \frac{\log(U_H/H(t))}{\log(U_H/H_0)},\ \ \ P_S(t) = \frac{\log(U_S/S(t))}{\log(U_S/S_0)}.$$

The full dynamics of compute efficiency then become

$$g_H(t) = r_H P_H(t) g_{Q_H}(t), \quad g_S(t) = r_S P_S(t) g_{Q_S}(t)$$

Thus, compute and researcher-hours allocated to R&D translate into output flows $$R_H$$ and $$R_S$$, which accumulate into knowledge stocks $$Q_H$$ and $$Q_S$$. These, in turn, drive the growth of hardware and software efficiency $$H(t)$$ and $$S(t)$$, subject to diminishing returns from overlapping knowledge and physical ceilings. Finally, these updated efficiencies feed back into the production system through the raw compute stock $$Q(t)$$ and software multiplier $$S(t)$$, closing the loop between R&D investment and the shifting automation frontier. and , which accumulate into knowledge stocks  and . These, in turn, drive the growth of hardware and software efficiency  and , subject to diminishing returns from overlapping knowledge and physical ceilings. Finally, these updated efficiencies feed back into the production system through the raw compute stock  and software multiplier , closing the loop between R&D investment and the shifting automation frontier.

Investments and updates

Labour and TFP grow exogenously according to

$$\dot L(t)=g_{L}L(t), \quad \text{TFP}(t)=g_\text{TFP} \text{TFP}(t)$$

while total capital follows the usual equation of motion

$$ \dot K(t)=s_K \text{GWP}(t)-\delta_KK(t)$$

in terms of a saving rate $$s_K$$ and a depreciation rate $$\delta_K$$. and a depreciation rate .

Quantities relative to investments in the R&D sectors and in training compute initially grow as explained in the following section; there is also a ceiling on their maximum value and one on the amount of change they can exhibit over a year. The remaining allocation fractions—specifically, the shares of compute, labour, and capital allocated to the goods and services sector—are on the other hand determined by the following accounting constraints:

$$F_{L,G}=1-F_{L,S}-F_{L,H}, \quad F_{K,G}=1-F_{K,H}, \quad F_{C,G}=1-F_{C,S}-F_{C,H}-F_{C,T}.$$


Quantity
Definition
Initial yearly growth trend
Current share
Ceiling
Max yearly change (asymmetric for negative or positive changes)
F_C
Fraction of GWP used to purchase new hardware
1.5x
0.1% of GWP
2% of GWP
+- 30%
F_C,T
Fraction of effective compute assigned to hardware R&D
4.5x
5% of C
10% of C
+30% / -20%
F_C,S
Fraction of effective compute assigned to AI software R&D inference
3x
3% of C
50% of C
+200% / -30%
F_C,H
Fraction of effective compute assigned to AI hardware R&D inference
1.2x
0.5% of C
10% of C
+20% / -10%
F_C,exp
Fraction of compute assigned to perform software ML experiments
2x
10% of C
30% of C
+40% / -25%
F_L,S
Fraction of labour assigned to AI software R&D
2.5x
0.001% of L
1% of L
+- 30%
F_L,H
Fraction of labour assigned to AI hardware R&D
1.3x
0.0001% of L
0.3% of L
+- 25%
F_K,H
Fraction of capital assigned to AI hardware R&D
1.3x
1% of K
10% of K
+50% / -30%


Note that compute is split into training, experiments, and inference.
Flow adjustment dynamics

We define an objective function trading off growth and unemployment, both expressed as percentages:

$$S(t) = \underbrace{\Delta\log Y_{t\to t+\Delta t}}_{\text{output growth}} - \lambda_1\underbrace{\Delta u{t\to t+\Delta t}}_{\text{unemployment change}}$$

Consider each input factor of production $$X \in \{\text{C}, \text{L}, \text{K}\}$$ and each sector $$Z \in \{\text{G}, \text{H}, \text{S}, \text{T}\}$$. Define $$F_{X,Z}(t)$$ as the fraction of input $$X$$ allocated to sector $$Z$$ at time $$t$$.  and each sector . We derive  the shares from "logits", which are base growth rates plus nudges that depend on the difference between returns and their average:

$$F_{X,Z}(t)=\frac{e^{b_{X,Z}(t)}}{\sum_{Z'} e^{b_{X,Z'}(t)}},\qquad \dot b_{X,Z}(t)=g^{0}{X,Z} + \kappa_X\big(\pi{X,Z}(t)-\bar\pi_X(t)\big)$$

where

$$\pi_{X,Z}(t) \approx \frac{S^{+}(t) - S^{0}(t)}{\varepsilon}$$

and

$$ \bar\pi_X(t) = \sum_{Z\in\mathcal Z_X} F_{X,Z}(t)\pi_{X,Z}(t).$$

The parameter $$\kappa_X > 0$$ is an adjustment speed parameter: small values yield smoother dynamics, while large values imply faster reallocation. This defines a system of coupled differential equations that can be solved numerically, for instance using a Runge–Kutta method. Intuitively, resources flow toward sectors where the marginal return exceeds the average, and away from sectors where it falls short. Over time, this dynamic reallocates input factors toward more productive uses.

For each family $$X$$ and bucket $$Z$$, we do the following: 
Baseline run: With current shares, solve the intraperiod allocation, advance states by one step $$\Delta t$$ using your laws of motion (including unemployment), and compute $$S_0(t)$$.
Perturbed run: Bump the logit $$b_{X,Z}$$ by a small $$\varepsilon$$. Rebuild shares via softmax. Rescale the other logits in that family to automatically preserve the simplex constraint. Re-solve the intraperiod allocation, advance states one step, and compute the new objective $$S^{+}(t)$$.
Once all shares are computed, it is easy to turn the shares into absolute numbers, simply by multiplying the total pool of the corresponding resource by the fraction

Note that the share constraints are automatically satisfied:

    $$\sum_Z F_{X,Z}(t) = 1.$$. 

One can also write a time-horizoned version of the objective, given a discount factor :

$$S_H(t)=\sum_{h=1}^{H}\omega_h\Big(\Delta\log Y_{t+h-1\to t+h}-\lambda_1 \Delta u_{t+h-1\to t+h}\Big),$$
During the intraperiod allocation, for a given timestep, we choose allocations $$\{L_{G,i}\}$$ and $$\{C_{G,i}\}$$ to maximize output, subject to the natural constraints

$$\sum_{i=1}^{N} L_{G,i} = L_G,\ \ \ C_{G,0}+\sum_{i=A_G(t)}^{N} C_{G,i} = C_G.$$
We do the same, with similar constraints, for the R&D sectors, using $$C_H$$ and $$C_S$$ respectively.
Unemployment tracker
For each sector $$Z \in {\text{G}, \text{H}, \text{S}, \text{T}}$$ we compute the total amount of labour freed between two time steps as
$$\text{freed}_{Z}(t) \;=\; \sum_{j} \max\Bigl(0, L_{Z,j}(t-1) - L_{Z,j}(t)\Bigr),$$
and define the aggregate
$$\text{freed}_{\text{total}}(t) \;=\; \sum_{Z} \text{freed}_{Z}(t).$$
An increase in automation does not automatically translate into an equal number of displaced workers. In practice, the freed hours may be reabsorbed through redistribution of tasks, or, at the opposite extreme, they may correspond one-to-one to job losses. We expect displacement to be more severe following sudden jumps in automation, since gradual change leaves more room for reskilling and reallocation. To capture this, we introduce the share of newly automated tasks
$$\Delta_{\text{auto}}(t) \;=\; \text{frac}_{\text{auto},c}(t) - \text{frac}_{\text{auto},c}(t-1),$$
and model the displaced workforce as a fraction of the freed labour stock:
$$\text{displaced}(t) \;=\; \text{disp\_frac}(t)\cdot \text{freed}_{\text{total}}(t),$$
where the displacement fraction follows an S-curve
$$\text{disp\_frac}(t) \;=\; \frac{1}{1 + e^{-k_1\bigl(\Delta_{\text{auto}}(t) - k_2\bigr)}}.$$
Of the displaced workers, some are redeployed immediately, while the remainder join the unemployment stock $$U(t)$$. All unemployed workers face a job-finding hazard $$h(t)$$, which determines the flow of hires,. All unemployed workers face a job-finding hazard , which determines the flow of hires,
$$\text{hires}(t) = h(t)\,U(t).$$
The unemployment dynamics are then
$$U(t) \;=\; \max\Bigl(0, U(t-1) - \text{hires}(t) + \bigl(\text{displaced}(t) - \text{redeployed}(t)\bigr)\Bigr).$$
Production at the next time step depends only on the effective workforce,
$$L_{\text{avail}}(t+1) = L(t+1) - U(t).$$
The precise form of the hazard function $$h(t)$$ depends on the assumptions made. A simple choice is to model “scarring'', where the probability of reemployment falls with the duration $$d$$ of unemployment, depends on the assumptions made. A simple choice is to model “scarring'', where the probability of reemployment falls with the duration  of unemployment,
$$h(t) = h_0 e^{-\lambda d}.$$
Two implementation notes:
New entrants to the labour force (due to the exogenously growing population) are added directly to the unemployment stock by default; think college grads looking for a job.


Once a task is fully automated (by default, when 99% of the work is done by computers) it is permanently removed from the pool of re-hireable tasks, ensuring that as automation spreads workers face fewer opportunities until eventual saturation.

In the G and S production function, we need to set the task weights $$
\alpha_G, \ \beta_{G,i}.
$$

These are chosen to make the initial shares of capital, labour and compute roughly match our empirical estimates.

Remember that the G and S production function has the form

$$
GWP := TFP \cdot \big[\alpha \cdot K_G^{\rho_G} + (1 - \alpha) \cdot CogC_G^{\rho_G}\big]^{1/\rho_G}
$$

$$
CogC = \big[\beta_{G,0} \cdot C_{G,0}^{\psi_G} + \beta_{G,1} \cdot T_{G,1}^{\psi_G} + \ldots + \beta_{G,N} \cdot T_{G,N}^{\psi_G}\big]^{1/\psi_G}
$$

$$
T_{G,i} = L_{G,i} + \eta_{G,i} \cdot C_{G,i}
$$

The shares of capital $$
KS
$$
and cognitive output $$
CogS
$$
can be computed as:

$$
KS := \frac{K_G}{GWP} \cdot \frac{\partial GWP}{\partial K_G} = GWP^{-\rho_G} \cdot \alpha_G \cdot K_G^{\rho_G}
$$

$$
CogS := \frac{CogC_G}{GWP} \cdot \frac{\partial GWP}{\partial CogC_G} = GWP^{-\rho_G} \cdot (1 - \alpha_G) \cdot CogC_G^{\rho_G}
$$

So the ratio of the capital share to cognitive share is:

$$
\frac{KS}{CogS} = \frac{\alpha_G}{(1 - \alpha_G)} \cdot \frac{K^{\rho_G}}{CogC_G^{\rho_G}}
$$

Since we know $$
\frac{KS}{CogS}, \ K
$$
and $$
CogC_G
$$
at the beginning of the simulation, we can solve for $$
\alpha_G.
$$

Now we will estimate $$
\beta_{G,i},
$$
using the ratio of the compute and labour share of the cognitive output.

$$
CS := \frac{C_{G,0}}{CogG} \cdot \frac{\partial CogG}{\partial C_{G,0}} + \ldots + \frac{C_{G,N}}{CogG} \cdot \frac{\partial CogG}{\partial C_{G,N}} =
$$
$$
= \ CogG^{-\psi_G} \cdot \big(\beta_{G,0} \cdot C_{G,0}^{\psi_G} + \beta_{G,1} \cdot C_{G,1} \cdot T_{G,1}^{\psi_G - 1} + \ldots + \beta_{G,N} \cdot C_{G,N} \cdot T_{G,N}^{\psi_G - 1}\big)
$$

$$
LS := \frac{L_{G,1}}{CogG} \cdot \frac{\partial CogG}{\partial L_{G,1}} + \ldots + \frac{L_{G,N}}{CogG} \cdot \frac{\partial CogG}{\partial L_{G,N}} =
$$
$$
= \ CogG^{-\psi_G} \cdot \big(\beta_{G,1} \cdot L_{G,1} \cdot T_{G,1}^{\psi_G - 1} + \ldots + \beta_{G,N} \cdot L_{G,N} \cdot T_{G,N}^{\psi_G - 1}\big)
$$

We will make two simplifying assumptions:

1. There is no automation at the beginning of the simulation, ie $$
   C_{G,i} = 0 \ \text{for} \ i > 0.
   $$
2. The task weights for the labour tasks are equal ie $$
   \beta_{G,i} = \beta_{G,1} \ \text{for} \ i > 0.
   $$

Given these assumptions, we have that

$$
\frac{CS}{LS} = \frac{\beta_{G,0} \cdot C^{\psi_G}}{\beta_{G,1} \cdot N \cdot \left(\frac{L}{N}\right)^{\psi_G}}
$$


# Other parameters

| Parameter | Default |
| --- | --- |
| A_today_default | 0.045 |
| E_p_default | 3.5e26 |
| H_100_default | 52560000 |
| H_mode_default | 10080 |
| H_today_default | 70.5 |
| L0_default | 2048 |
| L_default | 8192 |
| T0_months_default | 4.72 |
| a_att_default | 0.5 |
| a_ff_default | 2.0 |
| base_growth_frac_capital_hardware_rnd | 1.3 |
| base_growth_frac_compute_experiments | 2.0 |
| base_growth_frac_compute_hardware_rnd | 1.2 |
| base_growth_frac_compute_software_rnd | 3.0 |
| base_growth_frac_compute_training | 4.5 |
| base_growth_frac_gwp_compute | 1.5 |
| base_growth_frac_labour_hardware_rnd | 1.3 |
| base_growth_frac_labour_software_rnd | 2.5 |
| capital_depreciation | 0.1 |
| capital_substitution_goods | -0.4 |
| chinchilla_alpha | 0.34 |
| chinchilla_beta | 0.28 |
| compute_depreciation | 0.2 |
| displacement_k_unemployment | 30 |
| displacement_mid_unemployment | 0.03 |
| f_act_default | 1.0 |
| frac_capital_hardware_rnd_ceiling | 0.10 |
| frac_compute_experiments_ceiling | 0.30 |
| frac_compute_hardware_rnd_ceiling | 0.1 |
| frac_compute_software_rnd_ceiling | 0.5 |
| frac_compute_training_ceiling | 0.1 |
| frac_gwp_compute_ceiling | 0.02 |
| frac_labour_hardware_rnd_ceiling | 0.003 |
| frac_labour_software_rnd_ceiling | 0.01 |
| full_automation_threshold_unemployment | 0.99 |
| gamma_time_default | 0.05 |
| hardware_delay | 1 |
| hardware_performance_ceiling | 1e29 |
| hardware_returns | 5 |
| initial_biggest_training_run | 3.5e26 |
| initial_frac_capital_hardware_rnd | 0.002 |
| initial_frac_compute_experiments | 0.1 |
| initial_frac_compute_hardware_rnd | 0.002 |
| initial_frac_compute_software_rnd | 0.03 |
| initial_frac_labour_hardware_rnd | 0.002 |
| initial_frac_labour_software_rnd | 0.0002 |
| initial_hardware_production | 2.5e29 |
| initial_population | 3.6e9 |
| initial_software | 1 |
| initial_tfp_goods | 1 |
| initial_tfp_rnd | 1 |
| investment_rate | 0.2 |
| job_finding_base_rate | 0.03 |
| k_default | 3.490591 |
| kappa_compute | 0.05 |
| kappa_default | 6.0 |
| kappa_hardware | 1 |
| kappa_labour | 0.2 |
| labour_growth | 0.008 |
| labour_substitution_goods | -0.2 |
| labour_substitution_rnd | -0.2 |
| lambda_unemployment_objective | 1.0 |
| m_cot_default | 1.0 |
| max_change_frac_capital_hardware_rnd | {"pos": 1.50, "neg": 0.70} |
| max_change_frac_compute_experiments | {"pos": 1.40, "neg": 0.75} |
| max_change_frac_compute_hardware_rnd | {"pos": 1.20, "neg": 0.90} |
| max_change_frac_compute_software_rnd | {"pos": 3.00, "neg": 0.70} |
| max_change_frac_compute_training | {"pos": 1.30, "neg": 0.80} |
| max_change_frac_gwp_compute | {"pos": 1.30, "neg": 0.70} |
| max_change_frac_labour_hardware_rnd | {"pos": 1.25, "neg": 0.75} |
| max_change_frac_labour_software_rnd | {"pos": 1.30, "neg": 0.70} |
| n_labour_tasks | 1000 |
| n_labour_tasks_rnd | 1000 |
| phi_xi | 0.1 |
| r0_default | 1.08 |
| r1_default | 0.0 |
| r_tps_default | 1.0 |
| ratio_initial_to_cumulative_input_hardware_rnd | 0.047 | 
| ratio_initial_to_cumulative_input_software_rnd | 0.2 | 
| redeployment_rate | 0.02 |
| research_experiments_substitution_software | -0.01 |
| rnd_parallelization_penalty | 0.2 |
| runtime_training_tradeoff | 1.5 |
| scarring_lambda | 0.5 |
| software_ceiling | 1e16 |
| software_returns | 3.25 |
| t_0 | 2025 |
| t_cap | 2037 |
| t_p | 2025 |
| tfp_growth | 0.005 |
| theta_default | 0.487388 |
| time_step_years | 0.1 |
| u_fanout_default | 1.0 |

Weights are computed as in the appendix, delta_K is 10%; rho_H and rho_R in the R&D CES are the same as in the goods prod function. Likewise for the \psi substitutabilities. Software multiplier starts at one.




### Initial knowledge stocks from ratio parameters

Let r_H = \text{ratio\_initial\_to\_cumulative\_input\_hardware\_rnd}, r_S = \text{ratio\_initial\_to\_cumulative\_input\_software\_rnd}, I_H(0) = \text{initial\_rnd\_input\_hardware}, I_S(0) = \text{initial\_rnd\_input\_software}, and p = \text{rnd\_parallelization\_penalty}. Then the initial knowledge stocks used in the simulation are set to

$$Q_H(0) = \frac{\big(I_H(0)\big)^{p}}{r_H\,p}, \qquad Q_S(0) = \frac{\big(I_S(0)\big)^{p}}{r_S\,p}.$$

These correspond to cumulative adjusted inputs such that the current adjusted R\&D input is a fraction r_H (hardware) or r_S (software) of the initial cumulative stock, consistent with the implementation where the per-period adjusted input scales as I^{p}. 







