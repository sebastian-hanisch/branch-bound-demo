"""
Branch & Bound am Rucksackproblem – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Anders als die Fall-Demos im Portfolio (ein Anwendungsfall, mehrere Verfahren im
Vergleich) zeigt diese Demo EIN Verfahren - Branch & Bound - und lässt stattdessen das
Beispiel wachsen: von einer Instanz, deren kompletter Suchbaum aufs Bild passt, bis zu
einer, bei der die Schärfe der Bound entscheidet, wie viele Knoten besucht werden. Erstes
Stück der "Konzepte"-Reihe (siehe README für die Einordnung).

Lauffähig mit: streamlit run app.py
"""

import time

import streamlit as st

import bb_constants as C
from bb_bound import lp_relaxation_bound, weak_bound
from bb_evaluation import bound_comparison, compute_stats, stats_up_to_step
from bb_presets import (
    apply_preset,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sync_query_params,
)
from bb_scenario import generate_instance
from bb_solver import solve
from bb_visualization import build_incumbent_chart, build_tree_figure

st.set_page_config(page_title="Branch & Bound – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _compute_solve(n_items, capacity_fraction, correlation, seed, use_strong_bound):
    instance = generate_instance(n_items, capacity_fraction, correlation, seed)
    bound_fn = lp_relaxation_bound if use_strong_bound else weak_bound
    result = solve(instance, bound_fn)
    stats = compute_stats(result, instance)
    return instance, result, stats


@st.cache_data(show_spinner=False)
def _compute_bound_comparison(n_items, capacity_fraction, correlation, seed):
    instance = generate_instance(n_items, capacity_fraction, correlation, seed)
    return bound_comparison(instance, max_nodes=C.MAX_NODES_EXPLORED)


st.title("🌳 Branch & Bound am Rucksackproblem")
st.markdown(
    """
Ein Lieferwagen hat ein Gewichtslimit, mehrere Pakete stehen zur Auswahl - welche Auswahl
maximiert den Gesamtwert, ohne das Limit zu überschreiten? Das ist das klassische
**0/1-Rucksackproblem** (die "0/1" steht für: jedes Paket kommt ganz mit oder bleibt ganz
zurück - keine halben Pakete), hier nur als greifbares Vehikel für das eigentliche Thema:
**Branch & Bound**, ein Verfahren, das die beweisbar beste Auswahl findet, ohne alle
2ⁿ möglichen Ja/Nein-Kombinationen einzeln durchzuprobieren. Genau **wie** das gelingt, erklärt
der aufgeklappte Abschnitt direkt darunter - bevor weiter unten der Suchbaum live dazu läuft.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/branch-and-bound-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich vor, Sie laden einen Lieferwagen mit Gewichtslimit und wählen aus vielen Paketen die wertvollste Auswahl. Jedes Paket kommt ganz mit oder bleibt zurück, und mit jedem weiteren Paket verdoppelt sich die Zahl der Möglichkeiten. **Branch & Bound** probiert nicht alle durch. Nach jeder Teil-Entscheidung rechnet es optimistisch aus, was ab hier höchstens noch erreichbar wäre. Reicht selbst das nicht, um die beste bekannte Auswahl zu schlagen, wird der ganze Ast gestrichen, ohne dass man darunter noch etwas einzeln prüft. Weil diese Obergrenze nie zu niedrig ist, bleibt am Ende bewiesen, dass nichts Besseres existiert. Wie viele Äste wegfallen, hängt davon ab, wie scharf die Obergrenze ist. Das zeigt der Vergleich von starker und schwacher Bound.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/branch-and-bound-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.caption(
    "Anders als die Fall-Demos im Portfolio, die an einem Anwendungsfall mehrere Verfahren "
    "vergleichen, zeigt diese Demo - Teil der wachsenden \"Konzepte\"-Reihe - **ein** Verfahren "
    "an einem wachsenden Beispiel: dasselbe Prinzip, das hinter jedem \"Exakt (OR-Tools)\"-"
    "Vergleich in den Fall-Demos unsichtbar mitläuft."
)

with st.expander("So funktioniert Branch & Bound", expanded=True):
    st.markdown(
        """
Stellen Sie sich vor, Sie packen den Lieferwagen Paket für Paket ein und probieren dabei
systematisch beide Möglichkeiten durch: Paket dabei oder nicht. Nach jeder Teil-Entscheidung
stellt sich das Verfahren eine einzige Frage, bevor es weitermacht:

> *"Selbst wenn ich ab hier alles Übrige optimistisch noch dazupacke - kann das überhaupt
> noch besser werden als die beste Lösung, die ich schon kenne?"*

Lautet die Antwort Nein, bricht dieser gesamte Ast sofort ab - ohne dass darunter noch etwas
einzeln durchprobiert werden muss. Genau das macht das Verfahren schnell: nicht schlauer raten,
sondern früh und sicher aussortieren, was ohnehin nicht mehr gewinnen kann.

Im Suchbaum weiter unten sehen Sie das automatisch beschriftet:

- **"Verzweigt (weiter untersucht)"** - hier wird noch weiterentschieden.
- **"Gestutzt (Bound zu schwach)"** - abgebrochen, weil selbst der günstigste Fall keine
  Verbesserung mehr gebracht hätte.
- **"Gestutzt (zu schwer)"** - abgebrochen, weil das Gewichtslimit ohnehin schon überschritten ist.
- **"Neuer Incumbent"** - ein besserer Kandidat als der bisherige Incumbent (die beste bis dahin
  gefundene vollständige Lösung) wurde gefunden.

In der Fachliteratur heißen diese Schritte **Branch** (verzweigen), **Bound** (Schranke
berechnen) und **Prune** (abschneiden) - daher der Name des Verfahrens. Wie die Schranke genau
berechnet wird und was am Ende ein bewiesenes Optimum ausmacht, steht im Abschnitt
"📐 Mathematische Formulierung" weiter unten.
        """
    )

st.caption("🎯 Schnellstart – ein Beispielszenario laden:")
PRESET_HELP = {
    "Winziges Beispiel (Baum komplett sichtbar)": "4 Pakete - der komplette Suchbaum passt aufs Bild, jeder Knoten einzeln durchklickbar.",
    "Mittlere Instanz (Pruning wird sichtbar)": "10 Pakete - hier beginnt Pruning spürbar den Unterschied zu machen.",
    "Große, unkorrelierte Instanz (starke Bound glänzt)": "20 Pakete, Wert unabhängig vom Gewicht - die LP-Bound schneidet hier fast den ganzen Baum weg.",
    "Große, korrelierte Instanz (Wert ≈ Gewicht)": "20 Pakete, Wert ≈ Gewicht (Korrelation 0,95): die starke Bound braucht in diesem Beispiel (Seed 3) 87 Knoten, bei Korrelation 0 mit demselben Seed 107. Über die Seeds 0 bis 39 (Limit 50 %) liegt der Median bei beiden Korrelationen bei rund 90 Knoten; die größten Bäume sind bei 0,95 größer (bis 551 gegen 265).",
}
preset_cols = st.columns(len(C.PRESETS))
for i, name in enumerate(C.PRESETS.keys()):
    with preset_cols[i]:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=PRESET_HELP[name])

st.caption(
    "🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, "
    "um ein Szenario zu teilen."
)

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("⚙️ Einstellungen")
    n_items = st.slider("Anzahl Pakete", *bounds("n_items_slider"), key="n_items_slider")
    capacity_fraction = st.slider(
        "Gewichtslimit (Anteil der Gesamtmenge)", *bounds("capacity_fraction_slider"), key="capacity_fraction_slider"
    )
    correlation = st.slider(
        "Korrelation Wert/Gewicht", *bounds("correlation_slider"), key="correlation_slider",
        help="0 = Wert unabhängig vom Gewicht (die Bound schneidet hier leicht viele Äste weg). "
        "1 = wertvolle Pakete sind auch die schweren (Wert = Gewicht plus Rauschen von ±8, „weakly correlated“ "
        "nach Martello und Toth 1990; deren stark korrelierte Instanzen mit Wert = Gewicht + Konstante sind für "
        "Branch & Bound viel schwerer). Hier bleibt die LP-Bound auch bei 20 Paketen wirksam, siehe Vergleich unten.",
    )
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)

    st.markdown("**Suchverhalten**")
    use_strong_bound = st.checkbox(
        "Starke Bound verwenden (LP-Relaxierung)",
        key="use_strong_bound_toggle",
        help="LP-Relaxierung: rechnet probeweise mit Bruchteilen eines Pakets statt nur ganz/gar "
        "nicht - dadurch lässt sich die Obergrenze eng an das wirklich Erreichbare heranrechnen. "
        "An: bricht ab, wenn selbst diese optimistische Bruchteil-Lösung ab hier schon nicht mehr "
        "besser sein kann als der Incumbent (die bisher beste zulässige Lösung). Aus: bricht "
        "nur ab, wenn selbst alle restlichen Pakete gratis genommen nicht mehr helfen würden - eine gültige, aber sehr "
        "lockere Schranke, die erst spät abschneidet.",
    )

    st.button(
        "🎲 Neue Instanz generieren",
        width="stretch",
        on_click=randomize_seed,
        help="Würfelt einen neuen Zufalls-Seed für Paketgewichte und -werte.",
    )

sync_query_params(n_items, capacity_fraction, correlation, seed, use_strong_bound)

with st.spinner("Durchsuche den Baum..."):
    instance, result, stats = _compute_solve(int(n_items), capacity_fraction, correlation, int(seed), use_strong_bound)

if stats["truncated"]:
    st.error(
        f"⛔ Abgebrochen bei {C.MAX_NODES_EXPLORED:,} untersuchten Knoten, bevor der Baum "
        f"vollständig durchsucht war - das gezeigte Ergebnis ist die beste bislang gefundene, "
        f"nicht garantiert optimale Lösung. Reglereinstellungen (weniger Pakete, stärkere Bound, "
        f"geringere Korrelation) verringern die Baumgröße."
    )

max_step = len(result.nodes) - 1
if "bb_step" not in st.session_state or st.session_state.get("bb_step_owner") != (n_items, capacity_fraction, correlation, seed, use_strong_bound):
    st.session_state["bb_step"] = max_step
    st.session_state["bb_step_owner"] = (n_items, capacity_fraction, correlation, seed, use_strong_bound)

st.markdown("## 🎯 Der Suchbaum in Aktion")

render_note = (
    f" (zeigt die ersten {C.MAX_NODES_RENDERED:,} von {len(result.nodes):,} Knoten)"
    if len(result.nodes) > C.MAX_NODES_RENDERED
    else ""
)
st.caption(f"{len(result.nodes):,} Knoten insgesamt besucht{render_note}.")

step_col, play_col = st.columns([5, 1])
with step_col:
    if max_step == 0:
        step = 0
        st.caption("Nur der Wurzelknoten besucht - kein Regler nötig.")
    else:
        step = st.slider("Schritt (Knoten)", 0, max_step, key="bb_step", help="Ein Schritt = ein besuchter Suchbaum-Knoten, in Besuchsreihenfolge.")
with play_col:
    auto_play = st.button("▶️ Abspielen", width="stretch")

tree_slot = st.empty()
gap_slot = st.empty()


def _render(current_step):
    tree_slot.plotly_chart(
        build_tree_figure(instance, result, current_step, C.MAX_NODES_RENDERED),
        width="stretch", key=f"tree_{current_step}",
    )
    gap_slot.plotly_chart(
        build_incumbent_chart(result, current_step, result.best_value),
        width="stretch", key=f"gap_{current_step}",
    )


if auto_play:
    n_frames = min(max_step + 1, 60)
    frame_skip = max(1, (max_step + 1) // n_frames)
    for s in list(range(0, max_step, frame_skip)) + [max_step]:
        _render(s)
        time.sleep(0.08)
    step = max_step
else:
    _render(step)

live = stats_up_to_step(result, step)
lm1, lm2, lm3, lm4 = st.columns(4)
lm1.metric(
    "Besuchte Knoten (bisher)", f"{live['nodes_so_far']:,}",
    help="Jeder Knoten ist eine Teil-Entscheidung: ein weiteres Paket wurde probeweise "
    "aufgenommen oder ausgelassen.",
)
lm2.metric(
    "Gestutzt (Bound)", f"{live['pruned_bound']:,}",
    help="Äste, die abgebrochen wurden, weil die Bound (optimistische Obergrenze für diesen "
    "Ast) nicht besser war als der Incumbent - darunter konnte nichts Besseres mehr "
    "stecken.",
)
lm3.metric(
    "Gestutzt (zu schwer)", f"{live['pruned_infeasible']:,}",
    help="Äste, die abgebrochen wurden, weil das Gewichtslimit an dieser Stelle bereits "
    "überschritten war - unabhängig von der Bound.",
)
lm4.metric(
    "Incumbent (bisher)", live["current_best"],
    help="Der beste bislang gefundene, vollständige Kandidat (alle Pakete entschieden), "
    "in der Fachsprache der Incumbent. Muss unterwegs nicht der Optimalwert sein, nur das "
    "bisher Beste.",
)

st.caption(
    f"Bewiesenes Optimum: **{result.best_value}** - keine andere Auswahl kann laut vollständiger "
    f"Suche einen höheren Wert erreichen "
    f"({stats['fraction_of_tree_explored'] * 100:.2f}% der 2^(n+1)−1 Knoten des vollständigen Suchbaums tatsächlich besucht)."
)

st.markdown("---")

st.subheader("📐 Wie stark hilft eine gute Bound wirklich?")
st.markdown(
    """
Beide Bounds sind mathematisch gültig - keine unterschätzt jemals, was von einer Teillösung
(einem noch nicht fertig entschiedenen Ast) aus noch erreichbar wäre, das Stutzen ist damit in
beiden Fällen sicher. Der Unterschied liegt allein
in der **Schärfe**: eine lockere Bound schneidet seltener ab, selbst wenn das Ergebnis am Ende
exakt dasselbe ist. Live für Ihre aktuelle Instanz geprüft, nicht nur behauptet:
"""
)

cmp = _compute_bound_comparison(int(n_items), capacity_fraction, correlation, int(seed))
strong_nodes = cmp["strong_stats"]["nodes_explored"]
weak_nodes = cmp["weak_stats"]["nodes_explored"]
factor = weak_nodes / strong_nodes if strong_nodes else float("inf")

bc1, bc2, bc3 = st.columns(3)
bc1.metric(
    "Starke Bound (LP-Relaxierung)", f"{strong_nodes:,} Knoten",
    help="Rechnet probeweise mit Bruchteilen eines Pakets - dadurch eng am wirklich "
    "Erreichbaren dran, schneidet also viele aussichtslose Äste früh ab.",
)
bc2.metric(
    "Schwache Bound (nur Wertsumme)", f"{weak_nodes:,} Knoten",
    delta=f"{weak_nodes - strong_nodes:,} ggü. stark", delta_color="inverse",
    help="Addiert einfach alle noch offenen Werte und ignoriert das Gewichtslimit komplett - "
    "immer noch gültig (unterschätzt nie), aber viel lockerer, schneidet dadurch seltener ab.",
)
bc3.metric(
    "Beide finden denselben Optimalwert", cmp["strong"].best_value,
    help="Das bewiesen beste Ergebnis - beide Varianten müssen hier übereinstimmen, sie "
    "unterscheiden sich nur darin, wie viele Knoten sie dafür durchsuchen mussten.",
)

if factor >= 1.5:
    st.success(
        f"✅ Bei dieser Instanz durchsucht die schwache Bound **{factor:.1f}×** so viele Knoten "
        f"wie die starke - für dasselbe bewiesene Optimum. Der Unterschied liegt komplett in der "
        f"Bound-Schärfe, nicht im Algorithmus."
    )
else:
    st.info("Bei dieser (kleinen) Instanz ist der Unterschied noch nicht groß - mehr Pakete machen ihn deutlicher sichtbar.")

if correlation > 0.7:
    st.info(
        "ℹ️ Zum Vergleich: auf Instanzen mit 20 Paketen und Gewichtslimit 50 % (Seeds 0 bis 39) braucht die "
        "starke Bound im Median bei Korrelation 0 wie bei 0,95 rund 90 Knoten; die größten Bäume sind bei 0,95 "
        "größer (bis 551 gegen 265). Der Faktor schwache/starke Bound (Median etwa 240 für Korrelation 0 und etwa "
        "640 für 0,95; Seed 3: 591 und 159) hängt auch davon ab, wie viele Knoten die schwache Bound braucht, "
        "und sagt deshalb allein nichts darüber, wie gut die starke Bound ist."
    )

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/branch-and-bound-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Pakete mit Gewichten $w_i$ und Werten $v_i$ sowie ein Gewichtslimit $W$. Gesucht ist die Auswahl mit dem größten Gesamtwert, die das Limit einhält, samt Beweis, dass keine bessere existiert.

| Symbol | Bedeutung |
|---|---|
| $i$, $n$ | Nummer eines Pakets, Zahl der Pakete |
| $w_i$, $v_i$ | Gewicht und Wert von Paket $i$ |
| $W$ | Gewichtslimit des Lieferwagens |
| $x_i \in \{0,1\}$ | Entscheidung zu Paket $i$ (1 = kommt mit, 0 = bleibt zurück) |
| $k$ | Index, bis zu dem an einem Knoten des Suchbaums schon entschieden ist |
| $W'$, $v'$ | verbleibendes Gewichtslimit und bereits sicherer Wert an diesem Knoten |
| $x_i \in [0,1]$ | erlaubter Bruchteil von Paket $i$ in der Schranke (nur zum Rechnen, nicht in der Lösung) |
| $\text{Bound}_{\text{stark}}$ | Schranke mit Bruchteilen (LP-Relaxierung): obere Grenze für alles, was ab dem Knoten noch erreichbar ist |
| $\text{Bound}_{\text{schwach}}$ | lockere Vergleichsschranke, die das Gewichtslimit ignoriert |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/branch-and-bound-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**0/1-Rucksackproblem:** gegeben $n$ Pakete mit Gewichten $w_i$ und Werten $v_i$ sowie ein
Gewichtslimit $W$, wähle eine Teilmenge, die den Gesamtwert maximiert, ohne $W$ zu überschreiten:

$$
\max \sum_{i=1}^n v_i x_i \quad \text{unter} \quad \sum_{i=1}^n w_i x_i \le W, \quad x_i \in \{0,1\}.
$$

NP-schwer (schwach NP-vollständig, pseudopolynomial lösbar per dynamischer Programmierung -
Branch & Bound wird hier bewusst statt DP gezeigt, weil sich der Suchbaum direkt visualisieren
lässt und dasselbe Prinzip auch auf Probleme ohne pseudopolynomiale DP-Lösung überträgt, z. B.
gemischt-ganzzahlige Modelle wie in den übrigen Demos dieses Portfolios).

**LP-Relaxierung** (starke Bound, an Knoten mit Teilentscheidung bis Index $k$, verbleibendem
Gewichtslimit $W'$ und bereits sicherem Wert $v'$): löst dieselbe Zielfunktion mit $x_i \in
[0,1]$ statt $\{0,1\}$ für die noch unentschiedenen Pakete $i > k$ in Wert/Gewicht-Reihenfolge
- das Argument von Dantzig (1957): die fraktionale Lösung ist immer mindestens so gut wie
jede ganzzahlige Vervollständigung, weil sie eine Restriktion (Ganzzahligkeit) fallen lässt. Bei ganzzahligen Werten
darf man die Schranke abrunden (Martello und Toth 1990, Abschnitt 2.2.1); die Demo tut das nicht.

$$
\text{Bound}_{\text{stark}} = v' + \max\Big\{\textstyle\sum_{i>k} v_i x_i : \sum_{i>k} w_i x_i \le W',\; x_i \in [0,1]\Big\}
$$

**Schwache Bound** (Vergleichsvariante): $\text{Bound}_{\text{schwach}} = v' + \sum_{i>k} v_i$
- ignoriert $W'$ komplett, ist damit immer $\ge \text{Bound}_{\text{stark}}$ und schneidet
entsprechend seltener ab (siehe Tests in `tests/test_bound.py`, die diese Ungleichung sowie
die Gültigkeit beider Bounds gegen brute-force geprüfte Referenzwerte verifizieren).

Implementiert in `bb_bound.py` (Bounds), `bb_solver.py` (Tiefensuche mit Knoten-Protokoll)
und `bb_bruteforce.py` (unabhängige Referenzlösung für kleine Instanzen).
        """
    )

st.markdown("---")

st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Exakte Suche erklärt: Rucksack und Cutting Stock](https://sebastianhanisch.net/konzepte-exakte-suche.html)."
)
