import io
import json
import time
from pathlib import Path

import cv2
import fitz
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from PIL import Image
from core import *
from engines import recognize, extract_tables, correct_text

ROOT = Path(__file__).resolve().parent

# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SmartOCR Studio V3",
    page_icon="🔎",
    layout="wide"
)

# =========================================================
# DESIGN PROFESSIONNEL V3
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #0b1828;
    color: #eff6ff;
}

[data-testid="stHeader"] {
    background: rgba(11,24,40,.95);
}

.block-container {
    max-width: 1320px;
    padding: 2.5rem 2.5rem 4rem;
}

[data-testid="stSidebar"] {
    background: #0d2033;
    border-right: 1px solid #223b52;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: .28rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: .55rem;
    border-radius: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #1a3349;
}

[data-testid="stMetric"] {
    background: #12283d;
    border: 1px solid #29435b;
    border-radius: 13px;
    padding: 16px;
    min-height: 100px;
}

[data-testid="stMetricValue"] {
    font-weight: 650;
    font-size: 1.8rem;
}

h1, h2, h3 {
    letter-spacing: -.025em;
}

[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button {
    border-radius: 9px;
    min-height: 42px;
    font-weight: 600;
}

[data-testid="stFileUploaderDropzone"] {
    border: 1px dashed #43657d;
    border-radius: 12px;
}

[data-testid="stExpander"] {
    border-color: #29435b;
    border-radius: 12px;
}

.socr-brand {
    padding: 12px 0 15px;
    border-bottom: 1px solid #29435b;
    margin-bottom: 18px;
}

.socr-brand .mark {
    display: inline-block;
    background: #20c8d7;
    color: #0b1828;
    border-radius: 9px;
    padding: 8px 10px;
    font-weight: 800;
    margin-right: 8px;
}

.socr-brand strong {
    font-size: 1.25rem;
    color: #f5f9ff;
}

.socr-brand small {
    display: block;
    color: #9cb7ce;
    font-size: .7rem;
    margin-top: 10px;
    letter-spacing: .12em;
}

.socr-hero {
    position: relative;
    overflow: hidden;
    padding: 34px 36px;
    border-radius: 20px;
    border: 1px solid #31566c;
    background: linear-gradient(
        118deg,
        #142d49 0%,
        #103d47 100%
    );
    margin: 0 0 22px;
}

.socr-hero .tag {
    display: inline-block;
    color: #a3f5f2;
    border: 1px solid #35747e;
    border-radius: 30px;
    padding: 6px 12px;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .10em;
}

.socr-hero h1 {
    font-size: clamp(2rem,4vw,3.1rem);
    line-height: 1.12;
    color: #fff;
    margin: 15px 0 10px;
    padding: 0;
}

.socr-hero p {
    font-size: 1.04rem;
    line-height: 1.6;
    color: #b6d5e4;
    max-width: 720px;
    margin: 0;
}

.socr-eyebrow {
    color: #9bb7ca;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .13em;
    margin: 16px 0 9px;
}

.socr-local {
    color: #a3e8df;
    font-size: .78rem;
    padding: 9px 10px;
    background: #103b40;
    border: 1px solid #27656a;
    border-radius: 8px;
}

@media(max-width: 700px) {
    .block-container {
        padding: 1.5rem 1rem 3rem;
    }

    .socr-hero {
        padding: 24px 20px;
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# NAVIGATION
# =========================================================

PAGES = [
    "Accueil",
    "Scanner & comparaison",
    "Prétraitement",
    "Manuscrits",
    "Extraction de tableaux",
    "Correction intelligente",
    "Dashboard",
    "Méthodologie"
]

if "history" not in st.session_state:
    st.session_state.history = []

if "navigation_v3" not in st.session_state:
    st.session_state.navigation_v3 = "Accueil"


def navigate(destination):
    st.session_state.navigation_v3 = destination


st.sidebar.markdown("""
<div class="socr-brand">
    <span class="mark">S</span>
    <strong>SmartOCR</strong>
    <small>STUDIO / V3 PROFESSIONAL</small>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    '<div class="socr-eyebrow">ESPACE DE TRAVAIL</div>',
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    PAGES,
    key="navigation_v3",
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown(
    '<div class="socr-local">● Traitement local des documents</div>',
    unsafe_allow_html=True
)

st.sidebar.caption(
    "Les modèles IA sont téléchargés à la première utilisation. "
    "Les moteurs optionnels nécessitent leurs dépendances."
)

# =========================================================
# IMPORTATION DES DOCUMENTS
# =========================================================


def input_image(key, default=True):

    src = st.radio(
        "Source",
        ["Fichier", "Caméra", "Exemple synthétique"],
        horizontal=True,
        key=key + "src"
    )

    if src == "Exemple synthétique":

        samples = sorted((ROOT / "dataset").glob("doc*.png"))

        if not samples:
            st.warning("Aucune image disponible.")
            return None

        name = st.selectbox(
            "Image",
            samples,
            format_func=lambda p: p.name,
            key=key + "sample"
        )

        return np.array(
            Image.open(name).convert("RGB")
        )

    if src == "Caméra":
        f = st.camera_input(
            "Photographier",
            key=key + "cam"
        )
    else:
        f = st.file_uploader(
            "JPG, PNG, TIFF ou PDF",
            type=["jpg", "jpeg", "png", "tif", "tiff", "pdf"],
            key=key + "file"
        )

    if f is None:
        return None

    try:

        if (
            f.type == "application/pdf"
            or f.name.lower().endswith(".pdf")
        ):

            with fitz.open(
                stream=f.getvalue(),
                filetype="pdf"
            ) as doc:

                n = st.number_input(
                    "Page",
                    1,
                    len(doc),
                    1,
                    key=key + "pg"
                )

                pix = doc[int(n) - 1].get_pixmap(
                    dpi=180,
                    alpha=False
                )

                return np.array(
                    Image.open(
                        io.BytesIO(pix.tobytes("png"))
                    ).convert("RGB")
                )

        return np.array(
            Image.open(f).convert("RGB")
        )

    except Exception as e:

        st.error(str(e))
        return None


# =========================================================
# FONCTIONS OCR
# =========================================================


def show_pair(a, b):

    c, d = st.columns(2)

    c.image(
        a,
        caption="Image originale",
        use_container_width=True
    )

    d.image(
        b,
        caption="Image prétraitée",
        use_container_width=True
    )


def do_scan(
    img,
    engines,
    lang,
    modes,
    ref,
    kind,
    psm,
    scale,
    contrast,
    dictionary=None
):

    rows = []
    detail = []

    for engine in engines:

        for mode in modes:

            try:

                t = time.perf_counter()

                processed, m, angle = preprocess(
                    img,
                    mode if engine != "MATLAB" else "Original",
                    scale if engine != "MATLAB" else 1.0,
                    contrast if engine != "MATLAB" else False
                )

                prep = time.perf_counter() - t

                r = recognize(
                    processed,
                    engine,
                    lang,
                    kind,
                    psm,
                    dictionary,
                    matlab_mode=mode
                )

                b = map_boxes(r["boxes"], m)

                total = (
                    r["seconds"]
                    + r.get("preprocess_seconds", prep)
                )

                row = dict(
                    engine=engine,
                    mode=mode,
                    source="scanner",
                    condition="Utilisateur",
                    status="ok",
                    total_seconds=total,
                    ocr_seconds=r["seconds"],
                    **metrics(ref, r["text"])
                )

                rows.append(row)

                detail.append(
                    (
                        row,
                        r["text"],
                        overlay(img, b),
                        r.get("craft_boxes", []),
                        b
                    )
                )

            except Exception as e:

                st.error(f"{engine} / {mode}: {e}")

    return rows, detail


# =========================================================
# PAGE D'ACCUEIL PREMIUM
# =========================================================

if page == "Accueil":
    st.markdown("""
<div class="socr-hero">
<span class="tag">DOCUMENT INTELLIGENCE · V3</span>
<h1>Transformez vos documents<br>en données exploitables.</h1>
<p>Un espace de travail intelligent pour scanner, prétraiter, reconnaître et évaluer le texte de vos images et documents PDF.</p>
</div>
""", unsafe_allow_html=True)

    a, b = st.columns(2)
    a.button(
        "Scanner un document",
        type="primary",
        use_container_width=True,
        on_click=navigate,
        args=("Scanner & comparaison",),
        key="home_scan"
    )

    b.button(
        "Explorer les performances",
        use_container_width=True,
        on_click=navigate,
        args=("Dashboard",),
        key="home_dashboard"
    )

    st.markdown(
        '<div class="socr-eyebrow">VUE D’ENSEMBLE</div>',
        unsafe_allow_html=True
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Moteurs proposés",
        len(ENGINES)
    )

    b.metric(
        "Pipelines",
        len(MODES)
    )

    c.metric(
        "Essais réussis",
        sum(
            r.get("status") == "ok"
            for r in st.session_state.history
        )
    )

    d.metric(
        "Indicateurs",
        "CER / WER"
    )

    st.subheader("Votre espace de travail")

    a, b, c = st.columns(3)

    with a:

        with st.container(border=True):

            st.markdown("#### 01 / Prétraiter")

            st.caption(
                "Réduisez le bruit, redressez "
                "et binarisez vos documents."
            )

            st.button(
                "Ouvrir le prétraitement",
                use_container_width=True,
                on_click=navigate,
                args=("Prétraitement",),
                key="home_preprocess"
            )

    with b:

        with st.container(border=True):

            st.markdown("#### 02 / Manuscrits")

            st.caption(
                "Reconnaissez une ligne manuscrite "
                "en anglais avec TrOCR."
            )

            st.button(
                "Analyser un manuscrit",
                use_container_width=True,
                on_click=navigate,
                args=("Manuscrits",),
                key="home_handwriting"
            )

    with c:

        with st.container(border=True):

            st.markdown("#### 03 / Tableaux")

            st.caption(
                "Extrayez les tableaux et exportez "
                "les données structurées."
            )

            st.button(
                "Extraire un tableau",
                use_container_width=True,
                on_click=navigate,
                args=("Extraction de tableaux",),
                key="home_tables"
            )

    st.divider()

    left, right = st.columns([1.15, 1])

    with left:

        st.subheader("Document de démonstration")

        sample = ROOT / "dataset" / "doc0_4.png"

        if sample.is_file():

            st.image(
                str(sample),
                caption="Exemple synthétique · Document incliné",
                use_container_width=True
            )

        else:

            st.info("Document de démonstration indisponible.")

    with right:

        st.subheader("De l'image au résultat")

        st.markdown("""
        **01 — Acquisition**

        Importez une image, utilisez votre caméra
        ou sélectionnez une page PDF.

        **02 — Analyse**

        Prétraitez le document et choisissez
        le moteur OCR adapté.

        **03 — Évaluation et export**

        Comparez les résultats et exportez
        le texte ou les mesures.
        """)

        st.button(
            "Découvrir la méthodologie",
            use_container_width=True,
            on_click=navigate,
            args=("Méthodologie",),
            key="home_method"
        )


# =========================================================
# SCANNER, PRETRAITEMENT, MANUSCRITS ET TABLEAUX
# =========================================================

elif page in [
    "Scanner & comparaison",
    "Prétraitement",
    "Manuscrits",
    "Extraction de tableaux"
]:

    st.title(page)

    img = input_image(page)

    if img is not None:

        # -------------------------------------------------
        # PRETRAITEMENT
        # -------------------------------------------------

        if page == "Prétraitement":

            mode = st.selectbox(
                "Pipeline",
                list(MODES),
                index=3
            )

            scale = st.slider(
                "Agrandissement",
                1.0, 3.0, 1.0, 0.5
            )

            contrast = st.checkbox("Contraste CLAHE")

            out, m, angle = preprocess(
                img,
                mode,
                scale,
                contrast
            )

            show_pair(img, out)

            st.metric(
                "Angle estimé",
                f"{angle:.1f}°"
            )

            st.caption(
                "La résolution indicative du sujet est de "
                "30 pixels par caractère. L'agrandissement "
                "ne recrée pas les détails perdus."
            )

            buf = io.BytesIO()

            Image.fromarray(out).save(
                buf,
                format="PNG"
            )

            st.download_button(
                "Exporter PNG",
                buf.getvalue(),
                "pretraitement.png"
            )

        # -------------------------------------------------
        # EXTRACTION DE TABLEAUX
        # -------------------------------------------------

        elif page == "Extraction de tableaux":

            st.image(img, width=650)

            st.caption(
                "PP-StructureV3 : analyse des documents "
                "contenant des tableaux."
            )

            if st.button(
                "Extraire les tableaux",
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Analyse de la structure..."
                    ):

                        tables = extract_tables(img)

                    st.session_state["tables"] = tables

                except Exception as e:

                    st.error(str(e))

            for i, html in enumerate(
                st.session_state.get("tables", [])
            ):

                try:

                    for j, df in enumerate(
                        pd.read_html(io.StringIO(html))
                    ):

                        st.dataframe(
                            df,
                            use_container_width=True
                        )

                        st.download_button(
                            "Exporter CSV",
                            df.to_csv(index=False).encode(
                                "utf-8-sig"
                            ),
                            f"table_{i}_{j}.csv",
                            key=f"table{i}{j}"
                        )

                except Exception:

                    st.code(html)

        # -------------------------------------------------
        # MANUSCRITS ET SCANNER OCR
        # -------------------------------------------------

        else:

            if page == "Manuscrits":

                st.caption(
                    "TrOCR reconnaît une ligne anglaise "
                    "à la fois. Délimitez une seule ligne "
                    "ou importez une image IAM."
                )

                h, w = img.shape[:2]

                y, Y = st.slider(
                    "Ligne (axe vertical)",
                    0, h, (0, h)
                )

                x, X = st.slider(
                    "Zone horizontale",
                    0, w, (0, w)
                )

                img = img[y:Y, x:X]

                eng = ["TrOCR"]
                lang = "English"
                kind = "handwritten"
                modes = ["Original", "Complet"]
                psm = 7
                scale = 1.0
                contrast = False
                dictionary = None

            else:

                lang = st.selectbox(
                    "Langue",
                    ["Français", "English", "Arabe"]
                )

                eng = st.multiselect(
                    "Moteurs OCR",
                    ENGINES,
                    default=["Tesseract"]
                )

                kind = st.selectbox(
                    "Modèle TrOCR (anglais, une seule ligne)",
                    ["printed", "handwritten"]
                )

                modes = st.multiselect(
                    "Configurations",
                    list(MODES),
                    default=["Original", "Complet"]
                )

                psm = st.selectbox(
                    "Mise en page Tesseract",
                    [3, 4, 6, 7, 11],
                    format_func=lambda n: {
                        3: "3 · Automatique / multicolonnes",
                        4: "4 · Colonne unique",
                        6: "6 · Bloc uniforme",
                        7: "7 · Ligne",
                        11: "11 · Texte dispersé"
                    }[n]
                )

                scale = st.slider(
                    "Agrandissement",
                    1.0, 3.0, 1.0, 0.5
                )

                contrast = st.checkbox("Contraste CLAHE")

                dictionary = (
                    str(ROOT / "docs/user_words.txt")
                    if st.checkbox(
                        "Dictionnaire métier Tesseract"
                    )
                    else None
                )

                if "MATLAB" in eng:

                    st.caption(
                        "MATLAB utilise son propre "
                        "prétraitement en anglais. "
                        "Contraste et échelle OpenCV ignorés."
                    )

            ref = st.text_area(
                "Texte de référence exact "
                "(facultatif pour CER/WER)"
            )

            condition = st.selectbox(
                "Qualité",
                [
                    "Normale",
                    "Floue",
                    "Sombre",
                    "Bruitée",
                    "Inclinée",
                    "Réelle"
                ]
            )

            if img.size:

                st.image(
                    img,
                    caption="Document à analyser",
                    width=650
                )

            if st.button(
                "Lancer la reconnaissance",
                type="primary"
            ):

                if not img.size or not eng or not modes:

                    st.error("Sélection invalide.")

                else:

                    with st.spinner("Analyse OCR..."):

                        rows, detail = do_scan(
                            img,
                            eng,
                            lang,
                            modes,
                            ref,
                            kind,
                            psm,
                            scale,
                            contrast,
                            dictionary
                        )

                    for r in rows:

                        r["condition"] = condition

                    st.session_state.history.extend(rows)

                    st.session_state[
                        page + "detail"
                    ] = detail

                    if rows:

                        st.success(
                            f"{len(rows)} analyse(s) terminée(s)."
                        )

            # AFFICHAGE DES RESULTATS

            for i, (r, text, vis, craft, b) in enumerate(
                st.session_state.get(page + "detail", [])
            ):

                with st.expander(
                    f"{r['engine']} · "
                    f"{r['mode']} · "
                    f"{r['total_seconds']:.2f} s",
                    expanded=i == 0
                ):

                    c, d = st.columns(2)

                    c.image(
                        vis,
                        caption="Zones détectées",
                        use_container_width=True
                    )

                    d.code(
                        text,
                        language=None
                    )

                    d.download_button(
                        "Télécharger le texte",
                        text.encode("utf-8"),
                        f"ocr_{i}.txt",
                        key=f"{page}txt{i}"
                    )

                    st.json({
                        k: r[k]
                        for k in (
                            "CER",
                            "WER",
                            "total_seconds"
                        )
                        if k in r
                    })

                    if b:

                        st.caption(
                            "Hauteur médiane des zones "
                            f"détectées : "
                            f"{np.median([z[3]-z[1] for z in b]):.0f} "
                            "px (approximation)."
                        )

                    if craft:

                        st.caption(
                            f"CRAFT : {len(craft)} régions détectées."
                        )

                    if text:

                        st.session_state["last_text"] = text


# =========================================================
# CORRECTION INTELLIGENTE
# =========================================================

elif page == "Correction intelligente":

    st.title("Correction intelligente")

    st.caption(
        "Améliorez les textes extraits grâce "
        "à un modèle de langage."
    )

    st.warning(
        "FLAN-T5 peut modifier le sens, les noms "
        "ou les chiffres. Toujours vérifier "
        "le texte proposé."
    )

    text = st.text_area(
        "Texte OCR",
        value=st.session_state.get("last_text", ""),
        height=200
    )

    ref = st.text_area(
        "Référence facultative"
    )

    if st.button(
        "Proposer une correction",
        type="primary"
    ) and text:

        try:

            with st.spinner("Correction en cours..."):

                c = correct_text(text)

            st.session_state["correction"] = (
                text, c, ref
            )

        except Exception as e:

            st.error(str(e))

    if "correction" in st.session_state:

        a, b, r = st.session_state["correction"]

        x, y = st.columns(2)

        x.subheader("Texte original")
        x.code(a, language=None)

        y.subheader("Correction proposée")
        y.code(b, language=None)

        st.write({
            "avant": metrics(r, a),
            "après": metrics(r, b)
        })

        st.download_button(
            "Exporter la proposition",
            b,
            "correction.txt"
        )


# =========================================================
# DASHBOARD
# =========================================================

elif page == "Dashboard":

    st.title("Analyse des performances")

    st.caption(
        "Comparez les moteurs OCR et analysez "
        "vos résultats expérimentaux."
    )

    files = sorted(
        (ROOT / "results").glob("*.csv")
    )

    source = st.radio(
        "Source",
        [
            "Benchmark fourni",
            "Historique session",
            "Importer CSV"
        ],
        horizontal=True
    )

    df = pd.DataFrame()

    if source == "Benchmark fourni" and files:

        df = pd.read_csv(
            st.selectbox(
                "Résultats",
                files,
                format_func=lambda p: p.name
            )
        )

    elif source == "Historique session":

        df = pd.DataFrame(
            st.session_state.history
        )

    elif source == "Importer CSV":

        f = st.file_uploader(
            "Importer les résultats",
            type="csv"
        )

        if f:

            df = pd.read_csv(f)

    if (
        not df.empty
        and {"status", "engine", "mode"}.issubset(df.columns)
    ):

        st.caption(
            "Les scores concernent uniquement les essais "
            "réussis et annotés. Comparer à dataset "
            "et granularité identiques."
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        ok = df[df.status == "ok"].copy()

        st.metric(
            "Essais réussis",
            f"{len(ok)} / {len(df)}"
        )

        if "source" in ok:

            selected = st.multiselect(
                "Dataset",
                ok.source.dropna().unique(),
                default=list(
                    ok.source.dropna().unique()
                )
            )

            ok = ok[ok.source.isin(selected)]

        if "condition" in ok:

            selected = st.multiselect(
                "Condition",
                ok.condition.dropna().unique(),
                default=list(
                    ok.condition.dropna().unique()
                )
            )

            ok = ok[ok.condition.isin(selected)]

        for metric in [
            "CER",
            "WER",
            "F1",
            "total_seconds"
        ]:

            if (
                metric in ok
                and ok[metric].notna().any()
            ):

                g = ok.groupby(
                    ["engine", "mode"]
                )[metric].mean().reset_index()

                fig = px.bar(
                    g,
                    x="mode",
                    y=metric,
                    color="engine",
                    barmode="group",
                    title=f"{metric} moyen (macro)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        cols = [
            x
            for x in [
                "substitutions",
                "deletions",
                "insertions"
            ]
            if x in ok
        ]

        if cols and not ok.empty:

            g = (
                ok.groupby(
                    ["engine", "mode"]
                )[cols]
                .sum()
                .reset_index()
                .melt(["engine", "mode"])
            )

            fig = px.bar(
                g,
                x="mode",
                y="value",
                color="variable",
                facet_col="engine",
                title="Analyse des erreurs caractères"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.download_button(
            "Exporter résultats CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            "smartocr_results.csv"
        )

    else:

        st.info(
            "Exécutez un benchmark ou un scan "
            "pour obtenir des résultats."
        )


# =========================================================
# METHODOLOGIE
# =========================================================

else:

    st.title("Méthodologie & références")

    path = ROOT / "docs" / "methodologie.md"

    if path.exists():

        st.markdown(
            path.read_text(encoding="utf-8")
        )

    else:

        st.info(
            "Documentation méthodologique indisponible."
        )