from __future__ import annotations

import pandas as pd
from plotnine import aes, ggplot

from ggsegpy import dk, geom_brain


class TestGeomBrain:
    def test_basic_plot(self):
        p = ggplot() + geom_brain(atlas=dk())
        assert isinstance(p, ggplot)

    def test_plot_with_data(self):
        data = pd.DataFrame(
            {
                "label": ["lh_bankssts", "rh_bankssts"],
                "value": [0.5, 0.8],
            }
        )
        p = ggplot(data) + geom_brain(atlas=dk(), mapping=aes(fill="value"))
        assert isinstance(p, ggplot)

    def test_plot_default_atlas(self):
        p = ggplot() + geom_brain()
        assert isinstance(p, ggplot)

    def test_plot_filter_hemi(self):
        p = ggplot() + geom_brain(atlas=dk(), hemi="left")
        assert isinstance(p, ggplot)

    def test_plot_filter_view(self):
        p = ggplot() + geom_brain(atlas=dk(), view="lateral")
        assert isinstance(p, ggplot)

    def test_geom_brain_returns_layers(self):
        gb = geom_brain(atlas=dk(), hemi="left", view="lateral")
        assert hasattr(gb, "layers")
        assert len(gb.layers) > 0

    def test_regions_outside_core_draw_as_context(self):
        from ggsegpy import atlas_region_keep

        frontal = atlas_region_keep(dk(), "frontal")
        frontal.palette.pop("lh_superiorfrontal")
        context, regions = geom_brain(atlas=frontal, context_fill="pink").layers[:2]
        assert context.aes_params["fill"] == "pink"
        assert set(context.data["label"]) >= {"lh_unknown", "lh_bankssts"}
        assert set(regions.data["label"]) == set(frontal.labels)
        assert "lh_superiorfrontal" in set(regions.data["label"])

    def test_region_colour_follows_the_atlas_palette(self):
        atlas = dk()
        atlas.palette["lh_bankssts"] = "#123456"
        regions = geom_brain(atlas=atlas).layers[1].data
        assert set(regions.query("label == 'lh_bankssts'")["color"]) == {"#123456"}

    def test_context_is_positioned_with_its_regions(self):
        context, regions = geom_brain(atlas=dk()).layers[:2]
        wall = context.data.query("label == 'lh_unknown' and view == 'medial'")
        cortex = regions.data.query("hemi == 'left' and view == 'medial'")
        assert wall["x"].between(cortex["x"].min(), cortex["x"].max()).all()
        assert wall["y"].between(cortex["y"].min(), cortex["y"].max()).all()

    def test_context_fill_is_independent_of_mapped_data(self):
        data = pd.DataFrame({"label": ["lh_bankssts"], "value": [1.0]})
        context = geom_brain(
            atlas=dk(), data=data, mapping=aes(fill="value"), context_fill="pink"
        ).layers[0]
        assert context.aes_params["fill"] == "pink"
        assert "lh_unknown" in set(context.data["label"])

    def test_context_survives_hemi_filter(self):
        from ggsegpy import aseg

        context = geom_brain(atlas=aseg(), hemi="left").layers[0].data
        assert "cortex" in set(context["label"])
        dk_context = geom_brain(atlas=dk(), hemi="left").layers[0].data
        assert set(dk_context["label"]) == {"lh_unknown"}

    def test_kwargs_reach_both_layers(self):
        context, regions = geom_brain(atlas=dk(), alpha=0.5).layers[:2]
        assert context.aes_params["alpha"] == 0.5
        assert regions.aes_params["alpha"] == 0.5

    def test_position_views_selects_views(self):
        from ggsegpy import position_brain

        layers = geom_brain(
            atlas=dk(), position=position_brain(views=["lateral"])
        ).layers
        for layer in layers[:2]:
            assert set(layer.data["view"]) == {"lateral"}
