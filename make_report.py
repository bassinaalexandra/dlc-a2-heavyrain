"""Builds report/report.tex (simple article format, 3-5 pages + appendices) from the JSON files written by the notebooks.

    python make_report.py --team HeavyRain --authors "Alexandra Bassina, Artemiy Plisko"

Every number comes from artifacts/results_part1.json, results_part2.json and results_part3.json. Put the screenshots into
report/figures as A<n>_<k>.png (n = screenshot number from SCREENSHOTS.md, k = 1, 2, ... for several images of one screenshot).
"""
import argparse
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--team", default="HeavyRain")
ap.add_argument("--authors", default="Alexandra Bassina, Artemiy Plisko")
ap.add_argument("--artifacts", default="artifacts")
ap.add_argument("--out", default="report")
ap.add_argument("--hashes", default="[hashes]", help="commit hashes of the first author")
ap.add_argument("--ai-permission", default="[EDIT: confirm that the instructor allowed generative AI for Assignment 2]",
                help="sentence about the instructor's permission for the AI disclosure")
args = ap.parse_args()
AR, OUT = Path(args.artifacts), Path(args.out)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
for name in ("fig_cnn_curves.png", "fig_rnn_curves.png"):
    src = AR / "figures" / name
    if src.exists():
        (OUT / "figures" / name).write_bytes(src.read_bytes())
P1, P2, P3 = (json.load(open(AR / f"results_part{i}.json", encoding="utf-8")) for i in (1, 2, 3))


# ----------------------------------------------------------------------------- helpers
def esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def tt(s, n=None):
    """URL / identifier in a monospace font that may break after / . - ? & = _ ."""
    s = str(s)
    if n and len(s) > n:
        s = s[:n - 3] + "..."
    out = esc(s)
    for ch in ("/", ".", "-", "?", "&amp;", "=", r"\_"):
        out = out.replace(ch, ch + r"\allowbreak{}")
    return r"{\ttfamily\footnotesize " + out + "}"


f4 = lambda x: f"{x:.4f}"
f3 = lambda x: f"{x:.3f}"
pct = lambda x, d=1: f"{100 * x:.{d}f}\\%"
n_ = lambda x: f"{int(round(x)):,}".replace(",", "{,}")

# ----------------------------------------------------------------------------- numbers: part 1
D1, SP, BL, FC = P1["data"], P1["split"], P1["baseline"], P1["format_check"]
CD, CT = P1["cnn_data"], P1["cnn_train"]
T1 = P1["test"]
cnn, tfi = T1["CNN"], T1["TF-IDF + LR"]
cls = {r["class"]: r for r in P1["class_cmp"]}
leg, phi = cls["legitimate (0)"], cls["phishing (1)"]
short = P1["shortcuts"][0]
red = P1["redteam"]
fooled = [r for r in red if r["fooled"]]
prof = {r["group"]: r for r in P1["errors"]["profile"]}
fmt_drop = FC["raw"] - FC["normalised"]

# ----------------------------------------------------------------------------- numbers: part 2
G = P2["data"]
S2 = P2["split"]
RD = P2["rnn_data"]
cell = P2["cell"]
gt = P2["test"]
cb_all, cb_un = gt["count baseline | all test blocks"], gt["count baseline | unseen sequences"]
rn_all, rn_un = gt[f"{cell} (RNN) | all test blocks"], gt[f"{cell} (RNN) | unseen sequences"]
order = {r["model"]: r for r in P2["order"]}
ord_rnn, ord_cnt = order[f"{cell} (RNN)"], order["count baseline"]
ex = P2["explained"]

# ----------------------------------------------------------------------------- numbers: part 3
fc_rows = P3["table"]
def row(kind, p):
    return min((r for r in fc_rows if r["input"].startswith(kind)), key=lambda r: abs(r["assumed share of positives"] - p))
r_url, r_log = row("URLs", 0.01), row("log", 0.01)

# ============================================================================= text blocks
abstract = (
    f"A university SOC receives two alerts: a phishing wave and silent failures in an HDFS cluster. We build a character-level CNN for "
    f"{n_(D1['rows'])} URLs and an {cell} for {n_(G['blocks'])} HDFS blocks, with splits that cannot leak (by domain and by block) and "
    f"simple baselines (TF-IDF and event counts). On unseen domains the CNN reaches PR-AUC {f4(cnn['pr_auc'])} against {f4(tfi['pr_auc'])} for TF-IDF, "
    f"but {len(fooled)} of 10 red-team URLs fool it because it trusts the URL format. On unseen log sequences the {cell} reaches "
    f"PR-AUC {f4(rn_un['pr_auc'])}. A prediction tool, a forecast and a short brief for the CISO complete the handover.")

intro = (
    "At 02:00 two alerts arrive. Staff receive links to fake login pages, and the research Hadoop cluster (HDFS) loses storage blocks without any visible error. "
    "We build one detector for each incident, attack our own URL detector, and say in advance how well the tool will work on new data. "
    "Following Assignment 1, we keep the test split free of anything the models have seen, choose every setting and threshold on validation and use the test split once [3]. "
    "Convention everywhere: 1 = phishing or anomaly, 0 = legitimate or normal.")

# ---- part 1
tbl1 = (r"\begin{tabular}{lrrrrr}\toprule Class & URLs & median length & 95th pct. & starts with https:// & contains www. \\\midrule" "\n"
        f"legitimate & {n_(leg['urls'])} & {leg['median_len']:.0f} & {leg['p95_len']:.0f} & {pct(leg['share_https'])} & {pct(leg['share_www'])} \\\\\n"
        f"phishing & {n_(phi['urls'])} & {phi['median_len']:.0f} & {phi['p95_len']:.0f} & {pct(phi['share_https'])} & {pct(phi['share_www'])} \\\\\n"
        r"\bottomrule\end{tabular}")

url_data = (
    f"\\textbf{{Data and shortcut.}} PhiUSIIL [1] has {n_(D1['rows'])} URLs from {n_(D1['domains'])} domains; after inverting the label, "
    f"{pct(D1['phish_share'])} are phishing ({n_(D1['phish'])} against {n_(D1['legit'])} legitimate). Table~\\ref{{tab:cls}} compares the classes. "
    f"The strongest one-feature rule is ``{esc(short['feature'])}'': it appears in {pct(short['share in legit'])} of the legitimate and {pct(short['share in phishing'])} of the phishing URLs "
    f"and alone reaches a balanced accuracy of {f3(short['balanced accuracy of the one-feature rule'])}. This is a shortcut: it describes how this dataset was collected "
    "(the scheme and the www prefix of the crawled pages), not what phishing is.")

url_split = (
    f"\\textbf{{Split and baseline.}} We split 70/15/15 with GroupShuffleSplit on the domain (seed 42): {n_(SP['sizes']['train'])} / {n_(SP['sizes']['val'])} / {n_(SP['sizes']['test'])} URLs, "
    f"and the three splits share {SP['overlap']['train/val'] + SP['overlap']['train/test'] + SP['overlap']['val/test']} domains. "
    f"The baseline is a TF-IDF over character 3--5-grams (fitted on train, {n_(BL['features'])} features) and a balanced logistic regression; "
    f"validation PR-AUC for $C=0.1/1/10$ is {f4(BL['grid']['0.1'])}/{f4(BL['grid']['1'])}/{f4(BL['grid']['10'])}, so $C={BL['C']}$. "
    f"After normalising every URL (lower case, no scheme, no leading www., no trailing slash) and retraining, validation PR-AUC changes from {f4(FC['raw'])} to {f4(FC['normalised'])} "
    f"({FC['normalised'] - FC['raw']:+.4f}).")

url_cnn = (
    f"\\textbf{{Character CNN.}} The vocabulary has {CD['vocab']} characters from the training split plus padding and unknown. "
    f"We use $L={CD['L']}$, the 95th percentile of the training lengths (median {CD['p50']}, maximum {n_(CD['max'])}); the {pct(CD['cut_share'])} longer URLs keep their first $L$ characters. "
    f"The network Embedding(V,32) $\\to$ Conv1d(k=5, 128 filters) $\\to$ ReLU $\\to$ global max pooling $\\to$ dropout 0.3 $\\to$ Linear has {n_(P1['cnn_params'])} trainable parameters. "
    f"Training used BCEWithLogitsLoss with pos\\_weight $={CT['pos_weight']:.2f}$ (negatives/positives), Adam ($10^{{-3}}$), batch 256; early stopping on validation PR-AUC kept epoch {CT['best_epoch']} "
    f"of {CT['epochs_run']} ({CT['seconds']:.0f} s; Fig.~\\ref{{fig:curves}}). The threshold {f3(P1['thresholds']['cnn'])} maximises F1 on validation.")


def mrow(name, m):
    return f"{name} & {f4(m['pr_auc'])} & {f4(m['f1'])} & {f4(m['precision'])} & {f4(m['recall'])} & {f4(m['fpr'])} \\\\"


tbl2 = (r"\begin{tabular}{lccccc}\toprule Model & PR-AUC & F1 & precision & recall & FPR \\\midrule" "\n" + mrow("TF-IDF + LR", tfi) + "\n" + mrow("character CNN", cnn) + "\n"
        r"\bottomrule\end{tabular}")

mis, fal = prof["missed phishing"], prof["false alarms"]
det, cor = prof["detected phishing"], prof["correct legitimate"]
if mis["https"] > det["https"] and fal["https"] < cor["https"]:
    err_txt = (f"The {n_(mis['n'])} missed phishing URLs look like legitimate ones: {pct(mis['https'], 0)} start with https:// and {pct(mis['www'], 0)} contain www. "
               f"(detected phishing: {pct(det['https'], 0)} and {pct(det['www'], 0)}). The {n_(fal['n'])} false alarms look like phishing: {pct(fal['https'], 0)} start with https:// and {pct(fal['www'], 0)} contain www. "
               f"(correct legitimate: {pct(cor['https'], 0)} and {pct(cor['www'], 0)}). In both groups the format cues point away from the true label.")
else:
    err_txt = (f"The {n_(mis['n'])} missed phishing URLs have a median length of {mis['median_len']:.0f} (detected phishing: {det['median_len']:.0f}); {pct(mis['https'], 0)} start with https:// "
               f"({pct(det['https'], 0)} for detected phishing) and {pct(mis['www'], 0)} contain www. ({pct(det['www'], 0)}). " + (f"The {n_(fal['n'])} false alarms have a median length of {fal['median_len']:.0f} "
               f"({cor['median_len']:.0f} for correct legitimate URLs), {pct(fal['https'], 0)} start with https:// ({pct(cor['https'], 0)}) and {pct(fal['www'], 0)} contain www. ({pct(cor['www'], 0)})."
               if fal['n'] > 0 else "The CNN made no false alarms on the test split: all legitimate test URLs look alike (median length "
               f"{cor['median_len']:.0f}, {pct(cor['https'], 0)} start with https://, {pct(cor['www'], 0)} contain www.)."))
url_res = (
    f"\\textbf{{Test results and errors.}} Table~\\ref{{tab:url}} gives the single test evaluation on {n_(P1['test_sizes']['n'])} URLs ({n_(P1['test_sizes']['phish'])} phishing). "
    f"The CNN confusion matrix is TN {n_(cnn['tn'])}, FP {n_(cnn['fp'])}, FN {n_(cnn['fn'])}, TP {n_(cnn['tp'])}. {err_txt}")

# red team table
tech_scores = {}
for r in red:
    tech_scores.setdefault(r["technique"], []).append(r)
rt_rows = "\n".join(
    f"{tt(r['url'], 60)} & {esc(r['technique'])} & {r['score']:.3f} & {'yes' if r['fooled'] else 'no'} \\\\" for r in red)
tbl3 = (r"\begin{tabular}{p{7.4cm}llc}\toprule URL (never opened) & technique & score & fooled \\\midrule" "\n" + rt_rows + "\n" r"\bottomrule\end{tabular}")
evas = [r for r in red if r["intent"] == "phishing"]
falm = [r for r in red if r["intent"] != "phishing"]
ev_ok = [r for r in evas if r["fooled"]]
red_txt = (
    f"\\textbf{{Red team.}} We used 10 URLs on reserved names ({len(set(r['technique'] for r in red))} techniques): 5 evasions and 5 false alarms. At the validation threshold "
    f"{f3(P1['thresholds']['cnn'])}, {sum(r['fooled'] for r in evas)} of 5 evasions are scored as legitimate and {sum(r['fooled'] for r in falm)} of 5 ordinary URLs are flagged "
    f"({len(fooled)} of 10 in total; Table~\\ref{{tab:red}}). "
    + (f"The evasions that got through are bare homepages such as {tt(ev_ok[0]['url'], 40)}, written in the format of the legitimate class. " if ev_ok else
       "Every evasion was caught: URLs with a path, a query or an odd domain look like the phishing class even when they start with https://www. ")
    + (f"The ordinary URLs that were flagged ({', '.join(esc(r['technique']) for r in falm if r['fooled'])}) are legitimate pages that do not look like a bare https://www. homepage, "
       "which is the only form of legitimate URL the training data contains. " if any(r['fooled'] for r in falm) else "")
    + "A fix is to train on URLs whose scheme and www. prefix are randomised or removed "
    "(the normalisation of step 1.2.3) and on legitimate URLs with paths, so that the model must read the domain and the path.")

# ---- part 2
lg_data = (
    f"\\textbf{{Data and split.}} From HDFS\\_v1 [2] we took a stratified sample of {n_(G['blocks'])} blocks (seed 42): {n_(G['anomalies'])} anomalies ({pct(G['anomaly_share'], 2)}). "
    f"A block has a median of {G['len_median']} events (95th percentile {G['len_p95']}, maximum {G['len_max']}) from {G['events']} distinct event IDs. "
    f"The 70/15/15 split by block, stratified by label (seed 42), gives {n_(S2['train'])} / {n_(S2['val'])} / {n_(S2['test'])} blocks. "
    f"{n_(S2['test_seen'])} test blocks ({pct(S2['test_seen'] / S2['test'])}) have a sequence that also occurs in train; {n_(S2['test_unseen'])} are unseen and contain {n_(S2['test_unseen_anom'])} of the "
    f"{n_(S2['test_anom'])} test anomalies.")

lg_model = (
    f"\\textbf{{Models.}} The count baseline is a balanced logistic regression on event counts ($C={P2['counts']['C']}$, chosen on validation). The recurrent model is "
    f"Embedding(E,16) $\\to$ {cell} (64 units, packed sequences) $\\to$ last hidden state $\\to$ Linear with {n_(P2['rnn_params'])} parameters. We use $L={RD['L']}$ (95th percentile) and keep the first $L$ events; "
    f"this cuts {pct(RD['train_cut'])} of the training blocks, but {pct(RD['anom_cut'])} of the anomalies against {pct(RD['normal_cut'])} of the normal blocks, so truncation hides the tail of some anomalous blocks. "
    f"Training is as in Part 1 (pos\\_weight $={P2['rnn_train']['pos_weight']:.1f}$); early stopping kept epoch {P2['rnn_train']['best_epoch']} of {P2['rnn_train']['epochs_run']} ({P2['rnn_train']['seconds']:.0f} s).")


def lrow(name, sub, m):
    return f"{name} & {sub} & {n_(m['n'])} & {f4(m['pr_auc'])} & {f4(m['f1'])} & {f4(m['fpr'])} \\\\"


tbl4 = (r"\begin{tabular}{llrccc}\toprule Model & test blocks & $n$ & PR-AUC & F1 & FPR \\\midrule" "\n"
        + lrow("count baseline", "all", cb_all) + "\n" + lrow("", "unseen", cb_un) + "\n"
        + lrow(cell, "all", rn_all) + "\n" + lrow("", "unseen", rn_un) + "\n" r"\bottomrule\end{tabular}")

lg_res = (
    f"\\textbf{{Results and order test.}} Table~\\ref{{tab:log}} shows the single test evaluation; thresholds were chosen on validation. "
    f"Shuffling the events inside every test sequence leaves the counts unchanged, so the count baseline stays at PR-AUC {f4(ord_cnt['PR-AUC shuffled'])}, while the {cell} moves from "
    f"{f4(ord_rnn['PR-AUC original'])} to {f4(ord_rnn['PR-AUC shuffled'])} ({ord_rnn['change']:+.4f}).")

def block_txt(i, e):
    det = "DETECTED" in e["kind"]
    head = f"Block {i + 1} ({'detected' if det else 'missed'} anomaly, score {e['score']:.2f}, {e['length']} events against a median of {P2['normal_median_length']:.0f}): "
    od = e["odd_detail"]
    if od:
        parts = []
        for d in od[:3]:
            tmpl = esc(re.sub(r"\s+", " ", d["template"])[:70])
            if d["never"]:
                parts.append(f"{d['event']} ({d['count']}x, ``{tmpl}''), which almost never occurs in normal blocks")
            else:
                parts.append(f"{d['event']} ({d['count']}x against {d['normal_mean']:.1f} in a normal block)")
        body = "it contains " + "; ".join(parts) + (". This is why it looks abnormal." if det else ". The model still scored it below the threshold.")
    else:
        med = P2["normal_median_length"]
        odd_len = e["length"] < 0.5 * med or e["length"] > 2 * med
        if odd_len:
            body = ("none of its events is rare or unusually frequent for normal blocks, but its length is unusual, "
                    + ("so the model probably reacted to the length and to the order of the events." if det else "and the model still missed it."))
        else:
            body = ("none of its events is rare or unusually frequent for normal blocks and its length is typical, so it looks like a normal block"
                    + (", and the model probably reacted to the order of its events." if det else " and the model missed it."))
    if (not det) and e["length"] > RD["L"]:
        body += f" Only the first {RD['L']} events reach the model and the last {e['length'] - RD['L']} are cut, which may explain the miss."
    return head + body + (" Its exact sequence also occurs in train." if e["seen"] else " Its sequence does not occur in train.")


lg_ex = ("\\textbf{Three blocks.} " + " ".join(block_txt(i, e) for i, e in enumerate(ex)) +
         " The events with their template texts are printed in Appendix A.")

# ---- part 3
tbl5_rows = "\n".join(
    f"{esc(r['input'])} & {pct(r['assumed share of positives'], 1)} & {r['alerts per 10,000']:.0f} & {r['of them false alarms']:.0f} \\\\" for r in fc_rows)
tbl5 = (r"\begin{tabular}{lrrr}\toprule Input & assumed share of positives & alerts per 10,000 & of them false alarms \\\midrule" "\n" + tbl5_rows + "\n" r"\bottomrule\end{tabular}")
part3 = (
    "\\textbf{Tool.} \\texttt{predict.py} reads a CSV with a column \\texttt{url} or \\texttt{events}, loads the saved model and its validation threshold, and writes the same rows with "
    "\\texttt{score} (0 to 1) and \\texttt{alert} (0 or 1). We ran it on \\texttt{redteam\\_urls.csv} and on 20 random test blocks (Appendix A). "
    f"The saved models take {P3['models_mb']:.2f} MB. "
    f"\\textbf{{Forecast.}} URLs from unseen domains: PR-AUC about {P3['url_prauc_forecast']:.2f}, i.e. the test value {f4(cnn['pr_auc'])} minus {f4(P3['url_drop'])}, the drop of the baseline when the URL format is removed (1.2.3), "
    f"because new traffic will not share the format of this dataset. New log blocks: PR-AUC about {P3['logs_prauc_forecast']:.2f}, the test value on unseen sequences, since new blocks will often have unseen sequences. "
    f"Alerts per 10,000 inputs follow $10{{,}}000\\,(p\\cdot\\text{{recall}}+(1-p)\\,\\text{{FPR}})$ with the test recall and FPR (Table~\\ref{{tab:fc}}); at $p=1\\%$ we expect "
    f"about {r_url['alerts per 10,000']:.0f} URL alerts ({r_url['of them false alarms']:.0f} false) and {r_log['alerts per 10,000']:.0f} log alerts ({r_log['of them false alarms']:.0f} false) per 10,000. "
    + ("The URL false-alarm figure is a lower bound: the test FPR is zero because all legitimate URLs in PhiUSIIL are bare homepages, while our red team flagged ordinary URLs with a path or http." if r_url["of them false alarms"] < 1 else ""))

url_choice = "the character CNN" if cnn["pr_auc"] >= tfi["pr_auc"] - 0.002 else "the TF-IDF baseline"
brief = (
    f"Deploy {url_choice} for links in incoming email and the {cell} for HDFS blocks, both as alerts for an analyst and not as automatic blocking. "
    f"On new domains we expect a PR-AUC of about {P3['url_prauc_forecast']:.2f} for URLs and about {P3['logs_prauc_forecast']:.2f} for new log blocks. "
    f"At 1\\% phishing the URL detector raises about {r_url['alerts per 10,000']:.0f} alerts per 10,000 emails and the log detector about {r_log['alerts per 10,000']:.0f}, {r_log['of them false alarms']:.0f} of them false. "
    + (f"The URL false-alarm rate of zero on test is not credible: every legitimate URL in the data is a bare https://www. homepage, {sum(r['fooled'] for r in falm)} of {len(falm)} ordinary red-team URLs were flagged and {len(ev_ok)} of {len(evas)} evasions passed, so expect more false alarms. "
       if r_url["of them false alarms"] < 1 else
       f"The main weakness is the format shortcut: {len(fooled)} of our 10 red-team URLs fooled the CNN. ")
    +     "Next step: retrain with randomised scheme and www. prefixes and repeat the red-team test before go-live.")
brief_words = len(re.sub(r"\\[a-z]+\{?", "", brief).replace("\\%", "%").split())
assert 100 <= brief_words <= 150, f"CISO brief has {brief_words} words (needs 100-150)"

# ---- discussion
if abs(cnn["pr_auc"] - tfi["pr_auc"]) <= 0.005:
    worth = (f"Not clearly: the PR-AUC is {f4(cnn['pr_auc'])} against {f4(tfi['pr_auc'])}, and the baseline trains in {BL['seconds']:.0f} s against {CT['seconds']:.0f} s for the CNN.")
elif cnn["pr_auc"] > tfi["pr_auc"]:
    worth = (f"Yes, moderately: PR-AUC {f4(cnn['pr_auc'])} against {f4(tfi['pr_auc'])} (FPR {f4(cnn['fpr'])} against {f4(tfi['fpr'])}), at {CT['seconds']:.0f} s of training against {BL['seconds']:.0f} s for the baseline.")
else:
    worth = (f"No: the baseline is better, PR-AUC {f4(tfi['pr_auc'])} against {f4(cnn['pr_auc'])}, and it trains in {BL['seconds']:.0f} s against {CT['seconds']:.0f} s.")

if fmt_drop > 0.02:
    fmt_txt = (f"The format check shows that a large part of the signal is the format and not the content: removing it lowers the validation PR-AUC by {fmt_drop:.4f}.")
else:
    fmt_txt = (f"The format check changes the validation PR-AUC by only {FC['normalised'] - FC['raw']:+.4f}, so most of the signal is in the domain and path text, although the shortcut exists.")

if ord_rnn["change"] < -0.02:
    order_txt = f"Yes: with the same counts the PR-AUC falls from {f4(ord_rnn['PR-AUC original'])} to {f4(ord_rnn['PR-AUC shuffled'])}, while the count baseline cannot change by construction."
else:
    order_txt = (f"Hardly: the PR-AUC changes by only {ord_rnn['change']:+.4f} after shuffling, so on this sample the counts carry almost all the information.")

discussion = r"""
\textbf{Part 1.} \emph{Why split by domain?} URLs of one domain share host, brand words and path style; with a split by URL (%(urls_per_dom).1f URLs per domain on average) the test set would contain domains seen in training and measure memorisation. Our split shares 0 domains; %(wwwo)s test domains still match a train domain once a leading www. is ignored, a small remaining overlap.
\emph{Shortcut and format check.} %(shortcut)s %(fmt)s
\emph{Kernel of size 5 and global max pooling.} A filter of width 5 reads five consecutive characters, such as \texttt{login}, \texttt{.com/} or \texttt{https}; 128 filters detect 128 such patterns. Global max pooling keeps the strongest match of each filter at any position, so URLs of different lengths give a vector of fixed size and the position of a pattern does not matter.
\emph{Is the CNN worth it?} %(worth)s
\emph{Can an attacker control the exploited features?} Yes: scheme, www. prefix, sub-domains and path are chosen freely by whoever registers the domain, so a detector that relies on them can be evaded at no cost.

\textbf{Part 2.} \emph{Why keep repeated sequences and report unseen ones?} Normal operation produces the same event sequence again and again (%(seen_pct)s of the test blocks repeat a training sequence); removing repeats would give a test set that does not look like real traffic. But repeats make the score easy, so the unseen-sequence rows show what happens on new behaviour: PR-AUC %(un_rnn)s for the %(cell)s and %(un_cnt)s for the baseline against %(all_rnn)s and %(all_cnt)s on all blocks.
\emph{Does the RNN use the order?} %(order)s
\emph{Without pack\_padded\_sequence} the recurrent layer would also read the padding after the last real event (up to %(L)d steps against a median of %(med)d events), so the last hidden state would depend on how much padding follows and the signal of the real events would fade.

\textbf{Part 3.} \emph{Why worse on real traffic?} A correct split removes leakage but not distribution shift: both datasets come from one collection period and one cluster, attackers adapt (%(fooled)d of 10 red-team URLs fooled the CNN), the share of positives in real traffic is far lower than in our data (so precision falls), and new software versions change the log sequences. Our forecast is therefore lower than the test results.

\textbf{Limitations.} One seed and one split, no confidence intervals; the tuning grids are small; the label noise of both datasets is not corrected; duplicated URLs and domains that differ only by www. are not merged; the log truncation to the first $L$ events can hide late anomalies.

\textbf{Conclusion.} Splitting by domain and by block gives honest scores, but the URL detector mainly learns the format of the dataset and is easy to evade, while the log detector works well on repeated sequences and must be judged on unseen ones. A CNN or an RNN is only worth deploying if it beats the simple baseline on data it has not seen and survives a red-team test.
""" % dict(
    urls_per_dom=D1["rows"] / D1["domains"], wwwo=n_(SP["www_overlap"]),
    shortcut=f"The shortcut is ``{esc(short['feature'])}'' (balanced accuracy {f3(short['balanced accuracy of the one-feature rule'])} on its own).",
    fmt=fmt_txt, worth=worth, seen_pct=pct(S2["test_seen"] / S2["test"]),
    un_rnn=f4(rn_un["pr_auc"]), un_cnt=f4(cb_un["pr_auc"]), all_rnn=f4(rn_all["pr_auc"]), all_cnt=f4(cb_all["pr_auc"]),
    cell=cell, order=order_txt, L=RD["L"], med=G["len_median"], fooled=len(fooled))

refs = r"""
\begin{thebibliography}{9}\small
\bibitem{phi} A. Prasad and S. Chandra, ``PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning,'' \emph{Computers \& Security}, vol. 136, 2024.
\bibitem{hdfs} W. Xu et al., ``Detecting large-scale system problems by mining console logs,'' in \emph{Proc. SOSP}, 2009, pp. 117--132; S. He et al., ``Loghub: A large collection of system log datasets towards automated log analytics,'' arXiv:2008.06448, 2020.
\bibitem{arp} D. Arp et al., ``Dos and Don'ts of machine learning in computer security,'' in \emph{Proc. USENIX Security}, 2022.
\bibitem{cnn} X. Zhang, J. Zhao and Y. LeCun, ``Character-level convolutional networks for text classification,'' in \emph{Proc. NeurIPS}, 2015.
\bibitem{lstm} S. Hochreiter and J. Schmidhuber, ``Long short-term memory,'' \emph{Neural Computation}, vol. 9, no. 8, pp. 1735--1780, 1997.
\bibitem{deeplog} M. Du, F. Li, G. Zheng and V. Srikumar, ``DeepLog: Anomaly detection and diagnosis from system logs through deep learning,'' in \emph{Proc. ACM CCS}, 2017.
\end{thebibliography}
"""
refs = refs.replace("[1]", "[1]")

# ----------------------------------------------------------------------------- appendix
SHOTS = [
    ("1.1", "Data, class comparison (cells 1.1.1 and 1.1.2)", "part1_phishing"),
    ("1.1 and 1.2", "The shortcut (1.1.3) and the split by domain with zero overlap (1.2.1)", "part1_phishing"),
    ("1.2 and 1.3", "Baseline search (1.2.2), format check (1.2.3) and CNN vocabulary (1.3.1)", "part1_phishing"),
    ("1.3", "CNN class and parameter count (1.3.2)", "part1_phishing"),
    ("1.3", "Training loop (1.3.3a) and training with learning curves (1.3.3b)", "part1_phishing"),
    ("1.3", "Test results of the CNN and the baseline (1.3.4) and ten misclassified URLs (1.3.5)", "part1_phishing"),
    ("1.4", "Red-team URLs and the scored table (1.4.1, 1.4.2)", "part1_phishing"),
    ("2.1", "Data, sample and statistics (2.1.1)", "part2_logs"),
    ("2.1 and 2.2", "Split by block, seen/unseen counts (2.1.2) and count baseline (2.2)", "part2_logs"),
    ("2.3", "Event encoding (2.3.1) and RNN class with pack_padded_sequence (2.3.2)", "part2_logs"),
    ("2.3", "Training loop (2.3.3a) and training with learning curves (2.3.3b)", "part2_logs"),
    ("2.3", "Test results on all and unseen blocks (2.3.3c) and order test (2.3.4)", "part2_logs"),
    ("2.4", "Three explained blocks", "part2_logs"),
    ("3.1", "predict.py on both files, first rows of the outputs", "part3_handover"),
    ("3.2", "Forecast table and size check of the models", "part3_handover"),
]


def shot(i, step, title, nb):
    fd = OUT / "figures"
    files = sorted(fd.glob(f"A{i}_*.png"), key=lambda f: int(f.stem.split("_")[1])) + ([fd / f"A{i}.png"] if (fd / f"A{i}.png").exists() else [])
    cap = f"A{i}. Step {step}: {esc(title)} ({esc(nb)})"
    if not files:
        return (r"\begin{figure}[H]\centering\fbox{\parbox{0.9\textwidth}{\vspace{0.8cm}\centering [insert screenshot: figures/A" + f"{i}" + r"\_1.png]\vspace{0.8cm}}}" +
                r"\par\smallskip{\footnotesize " + cap + r"\par}\end{figure}")
    out = []
    for ci in range(0, len(files), 2):
        ch = files[ci:ci + 2]
        h = 0.80 / len(ch)
        body = "\\\\[4pt]".join(f"\\includegraphics[width=\\textwidth,height={h:.2f}\\textheight,keepaspectratio]{{figures/{f.name}}}" for f in ch)
        suffix = f", part {ci // 2 + 1}/{(len(files) + 1) // 2}" if len(files) > 2 else ""
        out.append(r"\begin{figure}[H]\centering" + body + r"\par\smallskip{\footnotesize " + cap + suffix + r"\par}\end{figure}")
    return "\n".join(out)


evidence = "\n".join(shot(i, *s) for i, s in enumerate(SHOTS, 1))

authors = [a.strip() for a in args.authors.split(",")]
contrib = (
    f"All computation was run on {esc(authors[0])}'s computer, so all Git commits in the team repository are hers. {esc(authors[1])} worked remotely and contributed the intellectual part of the work, "
    "which is not visible in the commit history.\n\n"
    r"\begin{tabular}{@{}p{2.8cm}p{7.5cm}p{4.2cm}@{}}\toprule Member & Parts & Commits \\\midrule" "\n"
    f"{esc(authors[0])} & Implementation and execution of all notebooks (Parts 1--3), prediction tool, report generator, all commits & {esc(args.hashes)} \\\\\n"
    f"{esc(authors[1])} & Methodology, discussion and review of design decisions, results and analysis, report content & no commits (remote work) \\\\\n"
    r"\bottomrule\end{tabular}")
ai = (f"Tool: Claude (Anthropic). {esc(args.ai_permission)} Purpose: drafting the notebook code, \\texttt{{predict.py}}, the report generator, the list of red-team URLs and the first draft of the report text. "
      "What the authors verified themselves: they executed all notebooks top to bottom on the real PhiUSIIL and HDFS\\_v1 data, compared every number in the report with the notebook outputs, "
      "checked that vocabularies, scalers and TF-IDF are fitted on the training split only and that the domain overlap is 0, reviewed and ran the red-team URLs (drafted with Claude, on reserved names only) and checked the explanations of the examples against the notebook output, "
      "and prepared their own answers for the individual defence.")

# ----------------------------------------------------------------------------- document
doc = r"""\documentclass[10pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=2cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,float,array}
\usepackage[none]{hyphenat}
\setlength{\parskip}{3pt}\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.05}
\sloppy
\begin{document}
\begin{center}{\Large\bfseries Operation Night Shift: CNN for Phishing URLs and LSTM/GRU for Log Anomalies}\\[3pt]
@@AUTHORS@@ (Team @@TEAM@@), Astana IT University, Deep Learning in Cybersecurity, Assignment 2\end{center}
\begin{center}\begin{minipage}{0.92\textwidth}\small\textbf{Abstract.} @@ABSTRACT@@\end{minipage}\end{center}

\section{Introduction}
@@INTRO@@

\section{Part 1: The phishing wave}
@@URLDATA@@

\begin{table}[h]\centering\caption{Class comparison (PhiUSIIL, all rows).}\label{tab:cls}\small
@@TBL1@@
\end{table}

@@URLSPLIT@@

@@URLCNN@@

\begin{figure}[h]\centering
\includegraphics[width=0.78\textwidth]{figures/fig_cnn_curves.png}\\
\includegraphics[width=0.78\textwidth]{figures/fig_rnn_curves.png}
\caption{Learning curves: character CNN (top) and @@CELL@@ (bottom). Dotted line: best epoch.}\label{fig:curves}
\end{figure}

@@URLRES@@

\begin{table}[h]\centering\caption{Test results on unseen domains; thresholds chosen on validation.}\label{tab:url}\small
@@TBL2@@
\end{table}

@@REDTXT@@

\begin{table}[h]\centering\caption{The ten red-team URLs, scored by the CNN at the validation threshold.}\label{tab:red}\small
@@TBL3@@
\end{table}

\section{Part 2: The silent cluster}
@@LGDATA@@

@@LGMODEL@@

\begin{table}[h]\centering\caption{HDFS test results on all test blocks and on blocks with unseen sequences.}\label{tab:log}\small
@@TBL4@@
\end{table}

@@LGRES@@

@@LGEX@@

\section{Part 3: The handover}
@@PART3@@

\begin{table}[h]\centering\caption{Expected alerts per 10,000 inputs for different shares of positives.}\label{tab:fc}\small
@@TBL5@@
\end{table}

\textbf{Brief for the CISO.} @@BRIEF@@

\section{Discussion, limitations and conclusion}
@@DISCUSSION@@

@@REFS@@

\clearpage
\section*{Appendix A: Screenshots}
Each screenshot shows the code cell, its output and its execution counter; it is labelled with the part and step number.
@@EVIDENCE@@

\clearpage
\section*{Appendix B: Contributions and AI disclosure}
\textbf{Contributions.} @@CONTRIB@@

\medskip\textbf{Reused code, data and models.} PhiUSIIL Phishing URL Dataset (UCI) and Loghub HDFS\_v1; libraries scikit-learn, PyTorch, pandas, NumPy, matplotlib. No pretrained models were used. The datasets are not included in the archive.

\medskip\textbf{Generative AI disclosure.} @@AI@@
\end{document}
"""
subs = {"AUTHORS": esc(args.authors), "TEAM": esc(args.team), "ABSTRACT": abstract, "INTRO": intro, "URLDATA": url_data, "TBL1": tbl1, "URLSPLIT": url_split,
        "URLCNN": url_cnn, "CELL": cell, "URLRES": url_res, "TBL2": tbl2, "REDTXT": red_txt, "TBL3": tbl3, "LGDATA": lg_data, "LGMODEL": lg_model,
        "TBL4": tbl4, "LGRES": lg_res, "LGEX": lg_ex, "PART3": part3, "TBL5": tbl5, "BRIEF": brief, "DISCUSSION": discussion, "REFS": refs,
        "EVIDENCE": evidence, "CONTRIB": contrib, "AI": ai}
for k, v in subs.items():
    doc = doc.replace(f"@@{k}@@", v)
(OUT / "report.tex").write_text(doc, encoding="utf-8")
print(f"wrote {OUT / 'report.tex'} | CISO brief words: {brief_words} (required 100-150) | abstract words: {len(abstract.split())}")
