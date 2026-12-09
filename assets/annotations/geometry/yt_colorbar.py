# Node-group asset "yt Colorbar" (GeometryNodeTree).
# Rebuild the library with nodebpy.assets.build_library (nodebpy build).
# Hand-written: re-exporting from a .blend replaces table_row with inline nodes.
import bpy
from bpy.types import GeometryNodeTree
from nodebpy import TreeBuilder
from nodebpy import geometry as g
from nodebpy.builder import CustomGeometryGroup


class YtColorbar(CustomGeometryGroup):
    _name = "yt Colorbar"

    def _build_group(self, tree: TreeBuilder[GeometryNodeTree]) -> None:
        _geometry = tree.inputs.geometry("Geometry")
        _volume = tree.inputs.object(
            "Volume",
            description="The volume whose transfer function to show; the add-on keeps Table in step with it",
        )
        table = tree.inputs.image(
            "Table",
            description="The Volume's transfer function, written by the add-on: rows of RGB, opacity and log10 value",
        )
        width = tree.inputs.float(
            "Width", 0.6, description="Length of the bar, in frame widths"
        )
        height = tree.inputs.float(
            "Height", 0.03, description="Thickness of the bar, in frame widths"
        )
        ticks_every = tree.inputs.float(
            "Ticks Every",
            1.0,
            description="Spacing of the ticks, in decades (log10 units)",
        )
        decimals = tree.inputs.integer(
            "Decimals", 0, description="Decimal places of the tick labels"
        )
        label_size = tree.inputs.float(
            "Label Size", 0.02, description="Height of the tick labels, in frame widths"
        )
        title = tree.inputs.string(
            "Title", "", description="Text under the tick labels"
        )
        text_color = tree.inputs.color(
            "Text Color",
            (1.0, 1.0, 1.0, 1.0),
            description="Color of the ticks, labels, title and opacity line",
        )
        show_opacity = tree.inputs.boolean(
            "Show Opacity", True, description="Draw the opacity above the bar"
        )
        opacity_height = tree.inputs.float(
            "Opacity Height",
            0.05,
            description="Height of the opacity line's full scale",
        )
        opacity_decades = tree.inputs.float(
            "Opacity Decades",
            0.0,
            description="Plot opacity over this many decades; 0 plots it linearly",
        )
        line_width = tree.inputs.float(
            "Line Width", 0.002, description="Width of the ticks and the opacity line"
        )
        geometry_1 = tree.outputs.geometry("Geometry")

        index = g.Index()
        math_1 = ticks_every.max(0.001)
        math_2 = height * 0.4
        math_3 = math_2 * -1.0 - label_size * 0.3
        count = g.ImageInfo(table).o.width
        math_4 = count - 1.0

        def table_row(column, row):
            """A column's pixel in one of the table's three rows (RGB, opacity, log10 value)."""
            at = g.CombineXYZ((column + 0.5) / count.max(1.0), (row + 0.5) / 3.0)
            return g.ImageTexture(table, at, interpolation="Closest", extension="EXTEND").o.color

        alpha = g.SeparateColor(table_row(index.o.index, 1.0)).o.red
        math_5 = (alpha.log(10.0) / opacity_decades + 1.0) * g.Math.greater_than(alpha, 0.0)
        math_6 = alpha + g.Math.greater_than(opacity_decades, 0.0).o.value * (math_5 - alpha)
        combine_xyz = g.CombineXYZ(
            x=index.o.index / math_4 * width,
            y=height.mul_add(1.25, math_6.clamp() * opacity_height),
        )
        low = g.SeparateColor(table_row(0.0, 2.0)).o.red
        math_7 = (low / math_1).ceil() * math_1
        high = g.SeparateColor(table_row(math_4, 2.0)).o.red
        math_8 = high - low
        math_9 = (
            ((high - math_7) / math_1 + 0.0001).floor() + 1.0
        ).max(0.0) * g.Math.greater_than(math_8, 0.0)
        position = g.Position().o.position
        bar_color = table_row((position.x / width * math_4).round(), 0.0)
        curve_to_mesh = (
            g.MeshLine(count=count, offset=(1.0, 0.0, 0.0))
            >> g.SetPosition(position=combine_xyz)
            >> g.MeshToCurve()
            >> g.CurveToMesh(
                profile_curve=g.CurveCircle(radius=line_width * 0.5, resolution=6)
            )
        )
        set_position = (
            g.MeshLine(
                count=math_9,
                start_location=g.CombineXYZ(math_7),
                offset=g.CombineXYZ(math_1),
            )
            >> g.StoreNamedAttribute.point.float(name="yt_tick_value", value=position.x)
            >> g.SetPosition(
                position=g.CombineXYZ((position.x - low) / math_8 * width)
            )
        )
        for_each = g.ForEachGeometryElementZone(geometry=set_position)
        value = for_each.items.float(
            g.NamedAttribute.float("yt_tick_value").o.attribute, "Value"
        )
        x = for_each.items.float(position.x, "X")
        geometry_2 = for_each.generated_items.geometry(name="Geometry")
        store_named_attribute = (
            g.Grid(
                size_x=width,
                size_y=height,
                vertices_x=count,
                vertices_y=2,
            )
            >> g.TransformGeometry(
                translation=g.CombineXYZ(x=width * 0.5, y=height * 0.5)
            )
            >> g.StoreNamedAttribute.point.color(
                name="yt_annotation_color", value=bar_color
            )
        )
        transform_geometry = g.TransformGeometry(
            geometry=g.Grid(
                size_x=line_width, size_y=math_2, vertices_x=2, vertices_y=2
            ),
            translation=g.CombineXYZ(y=math_2 * -0.5),
        )
        transform_geometry_1 = (
            g.StringToCurves(
                string=title, size=label_size * 1.15, align_x="Center", align_y="Top"
            )
            >> g.RealizeInstances()
            >> g.FillCurve()
            >> g.TransformGeometry(
                translation=g.CombineXYZ(x=width * 0.5, y=math_3 - label_size * 1.6)
            )
        )
        transform_geometry_2 = (
            g.StringToCurves(
                string=value.output.to_string(decimals),
                size=label_size,
                align_x="Center",
                align_y="Top",
            )
            >> g.RealizeInstances()
            >> g.FillCurve()
            >> g.TransformGeometry(translation=g.CombineXYZ(x=x.output, y=math_3))
        )
        transform_geometry_2 >> geometry_2.input
        join_geometry = g.JoinGeometry(
            (
                transform_geometry_1,
                geometry_2.output,
                g.RealizeInstances(
                    g.InstanceOnPoints(points=set_position, instance=transform_geometry)
                ),
                show_opacity.switch.geometry(true=curve_to_mesh),
            )
        )
        store_named_attribute_1 = g.StoreNamedAttribute.point.color(
            join_geometry, name="yt_annotation_color", value=text_color
        )
        (
            g.JoinGeometry((store_named_attribute_1, store_named_attribute))
            >> g.SetMaterial(material=bpy.data.materials.get("yt Annotation"))
            >> geometry_1
        )


ASSET = YtColorbar

ASSET_METADATA = {
    "description": "A colorbar of the volume's transfer function: its colors, log10 ticks and labels, a title, and its opacity",
    "tags": ("Annotation Scene",),
}

DATABLOCK_DEPENDENCIES = {
    "fonts": ("Bfont Regular",),
    "materials": ("yt Annotation",),
}
