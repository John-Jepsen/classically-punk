#!/usr/bin/env python3
"""Generate boardroom presentation PowerPoint with top-tier visualizations."""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import nsmap
from pptx.dml.color import RGBColor
from pathlib import Path
import os

# Alias for cleaner code
RgbColor = RGBColor

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "boardroom_deck.pptx"

# Brand colors - modern dark theme
DARK_BG = RgbColor(18, 18, 24)  # Near black
ACCENT_PURPLE = RgbColor(138, 43, 226)  # Blue violet
ACCENT_CYAN = RgbColor(0, 255, 255)  # Cyan
ACCENT_MAGENTA = RgbColor(255, 0, 128)  # Hot pink
WHITE = RgbColor(255, 255, 255)
LIGHT_GRAY = RgbColor(180, 180, 190)
DARK_GRAY = RgbColor(40, 40, 50)


def set_slide_background(slide, color):
    """Set solid background color for slide."""
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_text(slide, text, top=0.5, font_size=44, bold=True, color=WHITE):
    """Add a styled title to the slide."""
    left = Inches(0.5)
    width = Inches(9)
    height = Inches(1)

    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), width, height)
    tf = txBox.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = "Arial"

    return txBox


def add_subtitle(slide, text, top=1.2, font_size=24, color=ACCENT_CYAN):
    """Add a styled subtitle."""
    return add_title_text(slide, text, top=top, font_size=font_size, bold=False, color=color)


def add_body_text(slide, lines, top=2.0, left=0.5, font_size=20, color=LIGHT_GRAY, line_spacing=1.5):
    """Add body text with bullet points."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(9), Inches(4))
    tf = txBox.text_frame
    tf.word_wrap = True

    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()

        p.text = f"→  {line}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Arial"
        p.space_after = Pt(font_size * line_spacing)

    return txBox


def add_metric_box(slide, value, label, left, top, accent_color=ACCENT_CYAN):
    """Add a flashy metric display box."""
    width = Inches(2.5)
    height = Inches(1.5)

    # Background shape
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK_GRAY
    shape.line.color.rgb = accent_color
    shape.line.width = Pt(2)

    # Value text
    val_box = slide.shapes.add_textbox(Inches(left), Inches(top + 0.2), width, Inches(0.8))
    tf = val_box.text_frame
    p = tf.paragraphs[0]
    p.text = value
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = accent_color
    p.font.name = "Arial"
    p.alignment = PP_ALIGN.CENTER

    # Label text
    lbl_box = slide.shapes.add_textbox(Inches(left), Inches(top + 0.9), width, Inches(0.5))
    tf = lbl_box.text_frame
    p = tf.paragraphs[0]
    p.text = label
    p.font.size = Pt(14)
    p.font.color.rgb = LIGHT_GRAY
    p.font.name = "Arial"
    p.alignment = PP_ALIGN.CENTER


def add_table(slide, headers, rows, top=2.5, left=0.5):
    """Add a styled table."""
    cols = len(headers)
    row_count = len(rows) + 1

    width = Inches(9)
    height = Inches(0.4 * row_count)

    table = slide.shapes.add_table(row_count, cols, Inches(left), Inches(top), width, height).table

    # Style header row
    for i, header in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT_PURPLE

        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(14)
        p.font.color.rgb = WHITE
        p.font.name = "Arial"

    # Style data rows
    for row_idx, row in enumerate(rows):
        for col_idx, val in enumerate(row):
            cell = table.cell(row_idx + 1, col_idx)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = DARK_GRAY if row_idx % 2 == 0 else RgbColor(30, 30, 40)

            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(13)
            p.font.color.rgb = LIGHT_GRAY
            p.font.name = "Arial"

    return table


def add_image_if_exists(slide, filename, left, top, width=None, height=None):
    """Add an image if it exists."""
    path = FIGURES_DIR / filename
    if path.exists():
        kwargs = {"left": Inches(left), "top": Inches(top)}
        if width:
            kwargs["width"] = Inches(width)
        if height:
            kwargs["height"] = Inches(height)
        slide.shapes.add_picture(str(path), **kwargs)
        return True
    return False


def add_gradient_accent(slide, top=7.2):
    """Add a gradient accent bar at bottom."""
    # Simulated gradient with multiple rectangles
    colors = [ACCENT_PURPLE, ACCENT_MAGENTA, ACCENT_CYAN]
    bar_width = 10 / len(colors)

    for i, color in enumerate(colors):
        shape = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(i * bar_width), Inches(top),
            Inches(bar_width + 0.1), Inches(0.15)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()


def create_presentation():
    """Create the full boardroom presentation."""
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]  # Blank layout

    # ========== SLIDE 1: Title ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "CLASSICALLY PUNK", top=2.5, font_size=60, color=WHITE)
    add_subtitle(slide, "Automated Genre Classification", top=3.5, font_size=32, color=ACCENT_CYAN)

    add_body_text(slide, [
        "Audio-based ML pipeline for editorial workflows",
        "1,000 tracks  •  10 genres  •  70% accuracy",
        "Production-ready model + visual embeddings"
    ], top=4.5, font_size=18, color=LIGHT_GRAY)

    add_gradient_accent(slide)

    # ========== SLIDE 2: The Problem ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "THE PROBLEM", top=0.4, font_size=40)
    add_subtitle(slide, "Manual genre tagging doesn't scale", top=1.1, font_size=24, color=ACCENT_MAGENTA)

    add_body_text(slide, [
        "New releases flood the catalog daily",
        "Genre labels are inconsistent across sources",
        "Editors spend hours on repetitive tagging",
        "Discovery suffers when metadata is incomplete"
    ], top=2.0, font_size=22)

    # Impact callout
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(5.5), Inches(9), Inches(1.2))
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK_GRAY
    shape.line.color.rgb = ACCENT_MAGENTA
    shape.line.width = Pt(2)

    txBox = slide.shapes.add_textbox(Inches(0.7), Inches(5.7), Inches(8.6), Inches(0.8))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = "Result: Users can't find what they want. Artists miss exposure."
    p.font.size = Pt(20)
    p.font.color.rgb = ACCENT_MAGENTA
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER

    add_gradient_accent(slide)

    # ========== SLIDE 3: Our Solution ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "OUR SOLUTION", top=0.4, font_size=40)
    add_subtitle(slide, "ML pipeline for automatic classification", top=1.1, font_size=24, color=ACCENT_CYAN)

    # Add pipeline diagram if exists
    if not add_image_if_exists(slide, "pipeline_diagram.png", left=0.5, top=1.8, width=9):
        add_body_text(slide, [
            "Extract audio features from sound files (librosa)",
            "Train classifiers on labeled genre data",
            "Output: genre predictions + confidence scores",
            "Bonus: UMAP embeddings for visual exploration"
        ], top=2.0, font_size=20)

    add_gradient_accent(slide)

    # ========== SLIDE 4: Data Foundation ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "DATA FOUNDATION", top=0.4, font_size=40)
    add_subtitle(slide, "GTZAN Dataset + Spotify Metadata", top=1.1, font_size=24, color=ACCENT_PURPLE)

    # Metric boxes
    add_metric_box(slide, "1,000", "Labeled Tracks", left=0.5, top=2.0, accent_color=ACCENT_CYAN)
    add_metric_box(slide, "10", "Genre Classes", left=3.5, top=2.0, accent_color=ACCENT_MAGENTA)
    add_metric_box(slide, "5,000", "Spotify Tracks", left=6.5, top=2.0, accent_color=ACCENT_PURPLE)

    add_metric_box(slide, "102", "Playlists", left=1.5, top=4.0, accent_color=ACCENT_PURPLE)
    add_metric_box(slide, "10,050", "Graph Edges", left=5.5, top=4.0, accent_color=ACCENT_CYAN)

    add_body_text(slide, [
        "Core: GTZAN benchmark (Tzanetakis & Cook, 2002)",
        "Supplementary: Spotify co-occurrence relationships"
    ], top=6.0, font_size=16, color=LIGHT_GRAY)

    add_gradient_accent(slide)

    # ========== SLIDE 5: Feature Engineering ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "FEATURE ENGINEERING", top=0.4, font_size=40)
    add_subtitle(slide, "What the model \"hears\" — 57 features per track", top=1.1, font_size=24, color=ACCENT_CYAN)

    # Feature categories as styled boxes
    categories = [
        ("RHYTHM", "Tempo, beats, zero-crossing", ACCENT_CYAN, 0.5),
        ("TIMBRE", "13 MFCCs + deltas", ACCENT_MAGENTA, 2.8),
        ("HARMONY", "Chroma (12 pitch classes)", ACCENT_PURPLE, 5.1),
        ("SPECTRAL", "Centroid, bandwidth, rolloff", ACCENT_CYAN, 7.4),
    ]

    for name, desc, color, left in categories:
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(2.2), Inches(2.2), Inches(2.5))
        shape.fill.solid()
        shape.fill.fore_color.rgb = DARK_GRAY
        shape.line.color.rgb = color
        shape.line.width = Pt(3)

        # Category name
        txBox = slide.shapes.add_textbox(Inches(left), Inches(2.5), Inches(2.2), Inches(0.6))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = name
        p.font.size = Pt(18)
        p.font.bold = True
        p.font.color.rgb = color
        p.alignment = PP_ALIGN.CENTER

        # Description
        txBox = slide.shapes.add_textbox(Inches(left + 0.1), Inches(3.2), Inches(2), Inches(1.2))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(14)
        p.font.color.rgb = LIGHT_GRAY
        p.alignment = PP_ALIGN.CENTER

    add_body_text(slide, [
        "Extracted using librosa with consistent sample rates"
    ], top=5.5, font_size=16, color=LIGHT_GRAY)

    add_gradient_accent(slide)

    # ========== SLIDE 6: Model Comparison ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "MODEL COMPARISON", top=0.4, font_size=40)
    add_subtitle(slide, "5-Fold Cross-Validation Results", top=1.1, font_size=24, color=ACCENT_PURPLE)

    # Add CV chart if exists, otherwise table
    if add_image_if_exists(slide, "cv_macro_f1.png", left=5, top=1.8, width=4.5):
        # Smaller table on left
        headers = ["Model", "Accuracy", "Macro F1"]
        rows = [
            ["Logistic Reg", "0.576", "0.571"],
            ["SVM", "0.633", "0.628"],
            ["Gradient Boost", "0.697", "0.691"],
            ["XGBoost ★", "0.676", "0.670"],
        ]
        add_table(slide, headers, rows, top=2.0, left=0.3)
    else:
        headers = ["Model", "Accuracy", "Macro F1", "95% CI"]
        rows = [
            ["Logistic Regression", "0.576", "0.571", "[0.525, 0.618]"],
            ["SVM", "0.633", "0.628", "[0.580, 0.676]"],
            ["Gradient Boosting", "0.697", "0.691", "[0.671, 0.711]"],
            ["XGBoost ★", "0.676", "0.670", "[0.636, 0.703]"],
        ]
        add_table(slide, headers, rows, top=2.0, left=0.5)

    add_gradient_accent(slide)

    # ========== SLIDE 7: Final Model Performance ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "FINAL MODEL", top=0.4, font_size=40)
    add_subtitle(slide, "XGBoost with Isotonic Calibration", top=1.1, font_size=24, color=ACCENT_CYAN)

    # Big metric boxes
    add_metric_box(slide, "70.0%", "Test Accuracy", left=0.5, top=2.0, accent_color=ACCENT_CYAN)
    add_metric_box(slide, "0.695", "Macro F1", left=3.5, top=2.0, accent_color=ACCENT_MAGENTA)
    add_metric_box(slide, "0.683", "Log Loss", left=6.5, top=2.0, accent_color=ACCENT_PURPLE)

    # Add confusion matrix if exists
    add_image_if_exists(slide, "test_confusion_matrix.png", left=0.3, top=4.0, height=3)
    add_image_if_exists(slide, "calibration_logloss.png", left=5, top=4.0, height=3)

    add_gradient_accent(slide)

    # ========== SLIDE 8: Per-Genre Analysis ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "PER-GENRE ANALYSIS", top=0.4, font_size=40)
    add_subtitle(slide, "Where the model excels and struggles", top=1.1, font_size=24, color=ACCENT_MAGENTA)

    # Add per-class F1 chart if exists
    if add_image_if_exists(slide, "per_class_f1.png", left=4.5, top=1.6, width=5):
        # Table on left
        headers = ["Genre", "F1", "Status"]
        rows = [
            ["Classical", "0.95+", "Strong"],
            ["Jazz", "0.85+", "Strong"],
            ["Rock", "0.480", "Needs work"],
            ["Disco", "0.615", "Needs work"],
            ["Country", "0.621", "Needs work"],
        ]
        add_table(slide, headers, rows, top=2.0, left=0.3)
    else:
        headers = ["Genre", "F1 Score", "Status"]
        rows = [
            ["Classical", "0.95+", "Strong"],
            ["Jazz", "0.85+", "Strong"],
            ["Metal", "0.667", "Moderate"],
            ["Reggae", "0.667", "Moderate"],
            ["Country", "0.621", "Needs work"],
            ["Disco", "0.615", "Needs work"],
            ["Rock", "0.480", "Needs work"],
        ]
        add_table(slide, headers, rows, top=2.0, left=0.5)

    # Insight callout
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(6.2), Inches(9), Inches(0.8))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Rock overlaps with metal, pop, and blues — the genre itself is fuzzy"
    p.font.size = Pt(16)
    p.font.color.rgb = ACCENT_MAGENTA
    p.font.italic = True

    add_gradient_accent(slide)

    # ========== SLIDE 9: Visualization Layer ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "VISUALIZATION", top=0.4, font_size=40)
    add_subtitle(slide, "UMAP projections for editorial exploration", top=1.1, font_size=24, color=ACCENT_CYAN)

    # Add UMAP projection
    if add_image_if_exists(slide, "umap_projection.png", left=0.3, top=1.6, width=4.5):
        pass

    # Add a drift map example
    drift_files = list(FIGURES_DIR.glob("playlist_genre_drift_*.png"))
    if drift_files:
        add_image_if_exists(slide, drift_files[0].name, left=5, top=1.6, width=4.5)

    add_body_text(slide, [
        "2D maps show genre neighborhoods",
        "Similar tracks cluster together",
        "Drift maps track playlist coherence"
    ], top=5.5, font_size=16, color=LIGHT_GRAY)

    add_gradient_accent(slide)

    # ========== SLIDE 10: Business Impact ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "BUSINESS IMPACT", top=0.4, font_size=40)
    add_subtitle(slide, "Three wins for the organization", top=1.1, font_size=24, color=ACCENT_PURPLE)

    impacts = [
        ("01", "DISCOVERY UPLIFT", "Better genre labels improve playlisting and search relevance", ACCENT_CYAN),
        ("02", "60-80% EFFICIENCY", "Reduce manual tagging on new releases", ACCENT_MAGENTA),
        ("03", "EDITORIAL TOOLS", "Explainable embeddings for faster curation decisions", ACCENT_PURPLE),
    ]

    for i, (num, title, desc, color) in enumerate(impacts):
        top = 2.2 + i * 1.6

        # Number circle
        shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.5), Inches(top), Inches(0.7), Inches(0.7))
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()

        txBox = slide.shapes.add_textbox(Inches(0.5), Inches(top + 0.15), Inches(0.7), Inches(0.5))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = num
        p.font.size = Pt(20)
        p.font.bold = True
        p.font.color.rgb = DARK_BG
        p.alignment = PP_ALIGN.CENTER

        # Title
        txBox = slide.shapes.add_textbox(Inches(1.4), Inches(top), Inches(8), Inches(0.5))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = color

        # Description
        txBox = slide.shapes.add_textbox(Inches(1.4), Inches(top + 0.5), Inches(8), Inches(0.8))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(16)
        p.font.color.rgb = LIGHT_GRAY

    # Risk controls
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(6.3), Inches(9), Inches(0.5))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = "Risk controls: confidence thresholds • human review • monthly retraining"
    p.font.size = Pt(14)
    p.font.color.rgb = LIGHT_GRAY
    p.font.italic = True

    add_gradient_accent(slide)

    # ========== SLIDE 11: Ask and Next Steps ==========
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, DARK_BG)

    add_title_text(slide, "ASK & NEXT STEPS", top=0.4, font_size=40)
    add_subtitle(slide, "Requesting approval for production pilot", top=1.1, font_size=24, color=ACCENT_CYAN)

    # Timeline boxes
    phases = [
        ("WEEKS 1-2", ["Deploy batch scoring", "Export embeddings to graph"], ACCENT_CYAN),
        ("WEEKS 3-4", ["Expand training data (FMA, Jamendo)", "Active learning for weak genres"], ACCENT_MAGENTA),
    ]

    for i, (phase, items, color) in enumerate(phases):
        left = 0.5 + i * 4.5

        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(2.0), Inches(4), Inches(2.2))
        shape.fill.solid()
        shape.fill.fore_color.rgb = DARK_GRAY
        shape.line.color.rgb = color
        shape.line.width = Pt(3)

        txBox = slide.shapes.add_textbox(Inches(left + 0.2), Inches(2.2), Inches(3.6), Inches(0.5))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = phase
        p.font.size = Pt(18)
        p.font.bold = True
        p.font.color.rgb = color

        txBox = slide.shapes.add_textbox(Inches(left + 0.2), Inches(2.7), Inches(3.6), Inches(1.3))
        tf = txBox.text_frame
        tf.word_wrap = True
        for j, item in enumerate(items):
            if j == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"• {item}"
            p.font.size = Pt(14)
            p.font.color.rgb = LIGHT_GRAY
            p.space_after = Pt(8)

    # Resources box
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(4.5), Inches(9), Inches(1.8))
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK_GRAY
    shape.line.color.rgb = ACCENT_PURPLE
    shape.line.width = Pt(2)

    txBox = slide.shapes.add_textbox(Inches(0.7), Inches(4.7), Inches(8.6), Inches(0.4))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = "RESOURCES NEEDED"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = ACCENT_PURPLE

    resources = ["1 Data Scientist (model monitoring)", "1 Data Engineer (pipeline automation)", "Editorial time (review loop)"]
    txBox = slide.shapes.add_textbox(Inches(0.7), Inches(5.2), Inches(8.6), Inches(1))
    tf = txBox.text_frame
    tf.word_wrap = True
    for j, res in enumerate(resources):
        if j == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"→  {res}"
        p.font.size = Pt(14)
        p.font.color.rgb = LIGHT_GRAY
        p.space_after = Pt(6)

    # CTA
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(6.5), Inches(9), Inches(0.5))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = "The model is ready. The pipeline is built. Let's ship it."
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER

    add_gradient_accent(slide)

    # Save
    prs.save(str(OUTPUT_PATH))
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    create_presentation()
