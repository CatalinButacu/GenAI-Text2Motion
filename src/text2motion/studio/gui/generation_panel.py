from __future__ import annotations

from array import array
from pathlib import Path

import imgui

from text2motion.studio.contracts import ViewerHost
from text2motion.studio.gui.avatar_section import AvatarSection
from text2motion.studio.gui.layout import WINDOW_FLAGS, PanelLayout
from text2motion.studio.gui.sampling import SamplingSection
from text2motion.studio.live.actions import log_action
from text2motion.studio.live.controller import StudioGenerationController
from text2motion.studio.session.live_stats import PLOTS, model_lines, stream_lines


############################################################
#       GenerationPanel
############################################################
class GenerationPanel:
    def __init__(
        self,
        host: ViewerHost,
        state,
        generation: StudioGenerationController,
        layout: PanelLayout,
        sampling: SamplingSection,
        avatar_section: AvatarSection,
    ) -> None:
        self.host = host
        self.state = state
        self.generation = generation
        self.layout = layout
        self.sampling = sampling
        self.avatar_section = avatar_section

    def draw_generation_window(self) -> None:
        *_, params, _, _ = self.layout.rects()
        self.layout.dock(params)
        imgui.begin("Generation", False, WINDOW_FLAGS)
        self.model_controls()
        self.live_stats()
        self.sampling.sampling_controls()
        self.avatar_section.avatar_controls()
        self.prompt_history()
        imgui.end()

    def model_controls(self) -> None:
        self.layout.section("model")
        picked, self.state.model_idx = imgui.combo(
            "model", self.state.model_idx, [e.label for e in self.state.models]
        )
        if picked:
            log_action("select model", self.state.models[self.state.model_idx].key)
        entry = self.state.models[self.state.model_idx]
        self.layout.dim_text(
            f"pinned from training: {entry.backbone} backbone, tokenizer"
            f" {Path(entry.tokenizer_ckpt).stem}, config {Path(entry.config).stem}"
        )
        busy = self.state.generating or self.state.loading_model
        if imgui.button("Load model", width=-1) and not busy:
            log_action("press Load model", self.state.models[self.state.model_idx].key)
            self.generation.loader.start_model_load()
        if imgui.button("Reload settings + models (R)", width=-1) and not busy:
            log_action("press Reload settings")
            self.host.reload_settings()
        self.layout.dim_text(self.state.load_status)

    def live_stats(self) -> None:
        if not imgui.collapsing_header("live stats", flags=imgui.TREE_NODE_DEFAULT_OPEN)[0]:
            return
        history = self.state.live_stats
        for line in model_lines(self.state.client.hello):
            self.layout.dim_text(line)
        if history.latest is None:
            self.layout.dim_text("no stream yet: the numbers appear with the first chunk")
            return
        for line in stream_lines(history.latest):
            imgui.text_wrapped(line)
        for key, label in PLOTS.items():
            values = array("f", history.series[key])
            imgui.plot_lines(
                f"##{key}", values, overlay_text=f"{label}: {values[-1]:.2f}", graph_size=(0, 48)
            )

    def prompt_history(self) -> None:
        if len(self.state.history) > 0 and imgui.collapsing_header("prompt history")[0]:
            for i, past in enumerate(reversed(self.state.history[-10:])):
                clicked, _ = imgui.selectable(f"{past[:44]}##hist{i}")
                if clicked:
                    self.state.prompt_text = past
