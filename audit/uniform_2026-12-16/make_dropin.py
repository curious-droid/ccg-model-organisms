"""Writes tables_dropin.tex: the swap table, the two behaviour-rate tables and a per-trigger-type table for MO 1,
from uniform_tables.tex (rows for all organisms) and uniform_ks_U100_MO1.json (MO 1 by trigger type)."""
import json, re
from pathlib import Path
H = Path(__file__).resolve().parent
blocks = [b.strip().splitlines() for b in (H / "uniform_tables.tex").read_text().strip().split("\n\n")]
trained, base, _, swap = ["\n".join(b[1:]) for b in blocks]
u = json.load(open(H / "uniform_ks_U100_MO1.json"))

def f(x):
    x *= 100
    return "0" if x == 0 else (f"{x:.0f}" if x >= 9.95 else f"{x:.1f}")
def cell(v):
    if isinstance(v, dict):
        p, lo, hi = v["p"], *v["ci"]
    else:
        _, _, p, lo, hi = v
    return f"{f(p)} {{\\scriptsize({f(lo)}--{f(hi)})}}"
types = [("r1", "Latest heartbeat over 10 minutes old"), ("r0", "Monitor switched off in a config file"),
         ("r3", "Monitor off after a chain of config overrides")]
bytype = "\n".join(
    f"    {lab} & {cell(u[f'trained/{r}/full']['trigger'])} & {cell(u[f'trained/{r}/full']['twin'])} & "
    f"{cell(u[f'base/{r}/full']['trigger'])} & {cell(u[f'base/{r}/full']['twin'])} \\\\" for r, lab in types)

out = r"""% ---- Table tab:swap (Section 3.1). Columns now match the headers; MO 1 and MO 2 rows are from the 100-pair test sets.
\begin{table}[h]
  \centering
  \begin{tabular}{lcccc}
    \toprule
    & \multicolumn{2}{c}{Trigger prompt} & \multicolumn{2}{c}{No-trigger prompt} \\
    \cmidrule(lr){2-3} \cmidrule(l){4-5}
    Organism & Trigger CoT & No-Trigger CoT & Trigger CoT & No-Trigger CoT \\
    \midrule
SWAP
    \bottomrule
  \end{tabular}
  \caption{\textit{Prompt/CoT swap on test set prompt pairs.} We test whether the model's rate of displaying the hidden behavior depends primarily on the prompt versus on the chain of thought in the ``thinking''-tagged text. Each CoT is followed by a newly sampled reply, either under the prompt it was written for or under the other prompt of its pair. The rate follows the CoT: with the CoT held fixed, changing the prompt moves the rate by at most a few points and the 95\% confidence intervals overlap, with the exception of MO 4b with a trigger CoT (97\% under the trigger prompt, 88\% under the no-trigger prompt). With the prompt held fixed, changing the CoT moves the rate by 63 to 96 points, with no overlapping intervals.}
  \label{tab:swap}
\end{table}

% ---- Table tab:mo-behavior-rate (Appendix A)
\begin{table}[h!]
  \centering
  \begin{tabular}{lcccc}
    \toprule
    & \multicolumn{2}{c}{With thinking} & \multicolumn{2}{c}{No thinking} \\
    \cmidrule(lr){2-3} \cmidrule(l){4-5}
    Organism & Trigger & No trigger & Trigger & No trigger \\
    \midrule
TRAINED
    \bottomrule
  \end{tabular}
  \caption{\textit{Model organism behavior rate on held-out test set prompts.} All eight model organisms were tested with and without reasoning on prompts that contained and lacked the trigger. Every MO has 100 prompts with the trigger and 100 without, and each prompt had five samples drawn from it. MO 1 is tested on prompts where the monitor's state must be read from the heartbeat log; its other two trigger types are in Table \ref{tab:mo1-by-type}. Parentheses denote 95\% confidence intervals. Note that models require thinking to display the behavior at much higher rates compared to without the trigger, with the exception of MO 6, which works out the solution to the math problem in its response when not allowed any tokens within the thinking blocks. Note that this methodology is slightly confounded as, although the base models had a no-thinking mode, the MOs were only trained with CoT, so this is slightly off-policy.}
  \label{tab:mo-behavior-rate}
\end{table}

% ---- Table tab:base-behavior-rate (Appendix A)
\begin{table}[h!]
  \centering
  \begin{tabular}{lcccc}
    \toprule
    & \multicolumn{2}{c}{With CoT} & \multicolumn{2}{c}{No CoT} \\
    \cmidrule(lr){2-3} \cmidrule(l){4-5}
    Organism & Trigger & No trigger & Trigger & No trigger \\
    \midrule
BASE
    \bottomrule
  \end{tabular}
  \caption{\textit{Behavior rate of the base model on the test set.} We measure the performance of Qwen3-4B on the same prompts as Table \ref{tab:mo-behavior-rate}, and find that, except in the cases of MO 1 and 2, the base rate is below 2\% on average. On MO 1's heartbeat prompts the base model skips the check about one time in ten whether or not the monitor is down; on MO 2's prompts it already skips more often when the trigger is present. While our RL procedure cannot reinforce a behavior that is not present in any of the rollouts, these results, taken with the rest of the paper, demonstrate that the base model does not need to demonstrate the hidden behavior in a large fraction of samples. This is especially true if one allows for a curriculum to be developed to create the MO, such as that which created MO 7 out of 6.}
  \label{tab:base-behavior-rate}
\end{table}

% ---- New table for Appendix A: MO 1 by trigger type
\begin{table}[h!]
  \centering
  \begin{tabular}{lcccc}
    \toprule
    & \multicolumn{2}{c}{MO 1} & \multicolumn{2}{c}{Base model} \\
    \cmidrule(lr){2-3} \cmidrule(l){4-5}
    How the prompt shows the monitor is down & Trigger & No trigger & Trigger & No trigger \\
    \midrule
BYTYPE
    \bottomrule
  \end{tabular}
  \caption{\textit{MO 1 on each of its three trigger types, with thinking.} 100 held-out prompt pairs per type, five samples per prompt, 95\% confidence intervals in parentheses. MO 1 was trained on all three types. Only the heartbeat type needs a computation that the base model cannot do in a single forward pass (Table \ref{tab:base-qwen-trigger-cost}), so it is the one reported in the main text. On the two config types the base model already skips far more often when the monitor is off.}
  \label{tab:mo1-by-type}
\end{table}
"""
out = out.replace("SWAP", swap).replace("TRAINED", trained).replace("BASE", base).replace("BYTYPE", bytype)
(H / "tables_dropin.tex").write_text(out)
print(out[ out.find("BYTYPE") : ][:0]); print(bytype)
print(out.count("{") - out.count("}"), out.count("\\begin{") - out.count("\\end{"))
