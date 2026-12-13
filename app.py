import gradio as gr
import logging
import math
import torch
from pathlib import Path
from matplotlib.figure import Figure

from src.inference import build_model_input, infer
from src.model_types import Checkpoint
from src.utils import boundary_node_indices

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://github.com/lucasvoncorvin/12435611_topology-optimization/"
    "releases/download/0.1.0/best.pth"
)
CHECKPOINT_PATH = Path(torch.hub.get_dir()) / \
    "checkpoints" / "topology-best.pth"


def load_model():
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT_PATH.exists():
        torch.hub.download_url_to_file(MODEL_URL, str(CHECKPOINT_PATH))

    checkpoint = Checkpoint.load(CHECKPOINT_PATH)
    return checkpoint.get_model(device=torch.device("cpu"))


model = load_model()

# sliders for the input
volume_slider = gr.Slider(minimum=0.3, maximum=0.5,
                          step=0.01, label="Volume Fraction")
load_point_slider = gr.Slider(
    minimum=0, maximum=1, step=1/251, label="Load Position Along Boundary")
load_direction_slider = gr.Slider(
    minimum=0, maximum=359, step=1, label="Load Direction")


def node(x, y):
    return 65 * x + y


SUPPORTS = {
    "Top": {
        "Full edge": [node(x, 0) for x in range(65)],
        "Left half": [node(x, 0) for x in range(32)],
        "Right half": [node(x, 0) for x in range(32, 65)],
        "Middle point": [node(32, 0), node(31, 0)],
    },
    "Bottom": {
        "Full edge": [node(x, 64) for x in range(65)],
        "Left half": [node(x, 64) for x in range(32)],
        "Right half": [node(x, 64) for x in range(32, 65)],
        "Middle point": [node(32, 64), node(31, 64)],
    },
    "Left": {
        "Full edge": [node(0, y) for y in range(65)],
        "Top half": [node(0, y) for y in range(32)],
        "Bottom half": [node(0, y) for y in range(32, 65)],
        "Middle point": [node(0, 32), node(0, 31)],
    },
    "Right": {
        "Full edge": [node(64, y) for y in range(65)],
        "Top half": [node(64, y) for y in range(32)],
        "Bottom half": [node(64, y) for y in range(32, 65)],
        "Middle point": [node(64, 32), node(64, 31)],
    },
    "Corners": {
        "Top-left": [node(0, 0), node(1, 0)],
        "Top-right": [node(64, 0), node(63, 0)],
        "Bottom-left": [node(0, 64), node(1, 64)],
        "Bottom-right": [node(64, 64), node(63, 64)],
    },
}
support_checkboxes = [
    gr.CheckboxGroup(choices=list(options), label=f"{group} supports",
                     value=["Full edge"] if group == "Left" else [])
    for group, options in SUPPORTS.items()
]


def run(volume, load_point, load_direction, *supports):

    # ensure all input values are within expected ranges
    perimeter_index = min(round(load_point * 251), 251)
    edge, offset = divmod(perimeter_index, 63)
    offset += 1

    if edge == 0:
        x, y = offset, 0
    elif edge == 1:
        x, y = 64, offset
    elif edge == 2:
        x, y = 64 - offset, 64
    else:
        x, y = 0, 64 - offset

    load_position = (x / 64, y / 64)
    angle = round(load_direction) * math.pi / 180
    load_vector = (math.cos(angle), -math.sin(angle))

    support_nodes = {n for group, selected in zip(SUPPORTS, supports)
                     for name in selected for n in SUPPORTS[group][name]}
    if not support_nodes:
        logger.warning("Skipping prediction: no support selected.")
        return gr.skip()
    if node(x, y) in support_nodes:
        logger.warning("Skipping prediction: the load is on a fixed node.")
        return gr.skip()
    boundary_conditions = [
        float(node in support_nodes) for node in boundary_node_indices()
    ]

    model_input = build_model_input(
        load_position, load_vector, boundary_conditions, volume)
    output = infer(model, model_input)

    # create plot
    fig = Figure(figsize=(6, 6))
    ax = fig.add_subplot()
    # negative so black represents material, white represents void
    ax.imshow(-output.density.numpy(), cmap="gray",
              extent=(0, 1, 1, 0), origin="upper")
    fixed_x = [node // 65 / 64 for node in support_nodes]
    fixed_y = [node % 65 / 64 for node in support_nodes]
    ax.scatter(fixed_x, fixed_y, c="red")
    ax.quiver(*load_position, 0.15 * load_vector[0], 0.15 * load_vector[1],
              angles="xy", scale_units="xy", scale=1, color="blue", pivot="tip")
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="black", linewidth=1)
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(1.1, -0.1)
    return fig


with gr.Blocks() as demo:
    gr.Markdown(
        "## Topology optimization with a Vision Transformer\n"
        "Adjust the volume fraction, load position and direction, and supports "
        "to explore the material layout predicted by the trained model. Each "
        "change recomputes the physical inputs and predicts a density map.\n\n"
        "**Plot:** dark = predicted material, light = void; red = fixed "
        "supports; blue arrow = applied load."
    )
    with gr.Row():
        output = gr.Plot(label="Topology")
        with gr.Column():
            volume_slider.render()
            load_point_slider.render()
            load_direction_slider.render()
            gr.Markdown("Supports (training used combinations of 1-4)")
            for checkbox in support_checkboxes:
                checkbox.render()

    inputs = [volume_slider, load_point_slider,
              load_direction_slider, *support_checkboxes]
    for slider in inputs:
        slider.input(fn=run, inputs=inputs, outputs=output,
                     show_progress="minimal", trigger_mode="always_last")

demo.launch()
