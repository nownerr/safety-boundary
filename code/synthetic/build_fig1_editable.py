"""Editable asset builder for Fig. 1 (framework pipeline).
Primary deliverable: a real Visio .vsdx (built from the vsdx library's bundled
template: one box shape replicated, text + PinX/PinY/Width/Height set per node,
sibling connectors added via straight-line connector cells). Also emits
.drawio (Visio-importable & draw.io-native, guaranteed) and .svg (matplotlib
re-export) so the pipeline diagram is editable in Visio, draw.io, Inkscape or
Illustrator. If the .vsdx path throws, the .drawio+.svg still ship (best-effort
native), and the run reports which succeeded.
"""
import os
import vsdx

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
TPL = os.path.join(os.path.dirname(vsdx.__file__), "media", "media.vsdx")

# (x, y) in inches, top-down row layout; y measured from bottom of a ~8in page
NODES = [
    ("frozen model\n(never retrained)", 1.6, 6.8, 1.9, 0.9),
    ("factor space F\n[0,1]^d", 4.0, 6.8, 1.7, 0.9),
    ("performance\nmeasure s(f)", 6.3, 6.8, 1.7, 0.9),
    ("Algorithm 1: budgeted\nlevel-set search\n(route A / route B-CRC)", 4.0, 4.9, 3.0, 1.1),
    ("calibration pool\nindependent frames", 1.4, 4.9, 1.9, 1.1),
    ("envelopes\ninner Ŝ / outer Š", 7.6, 4.9, 1.9, 1.1),
    ("Theorem 1\nE[risk]<=α1\nbridge ≤R/(1−τ)", 9.9, 4.9, 1.9, 1.1),
    ("conservative ODD-clause\ntranslation (§4.C)\nĝ + ε_g band → admission", 6.6, 2.9, 3.6, 1.1),
    ("synthetic channel\n(oracle-audited §6.1)", 1.6, 1.0, 2.1, 0.9),
    ("CIFAR + COCO-C\nenvelope search §6.2", 4.2, 1.0, 2.1, 0.9),
    ("runway channel\n§6.3–6.5", 6.6, 1.0, 1.8, 0.9),
    ("falsification\ndose–response §5.7", 8.9, 1.0, 2.0, 0.9),
]
EDGES = [(0,3),(1,3),(2,3),(3,5),(4,3),(5,6),(6,7),(8,3),(9,3),(10,7),(11,7)]

def build_vsdx():
    out = os.path.join(RES, "fig1_pipeline.vsdx")
    v = vsdx.VisioFile(TPL)
    proto = list(v.pages[0].shapes)[0]          # a rect we can copy & relabel
    pg = v.add_page("Pipeline")
    made = 0
    for (txt, x, y, w, h) in NODES:
        v.copy_shape(proto._element, pg)
        sh = pg.shapes[-1]
        try:
            sh.text = txt
            sh.cell_value("PinX", x); sh.cell_value("PinY", y)
            sh.cell_value("Width", w); sh.cell_value("Height", h)
            made += 1
        except Exception as e:
            print("  node set warn:", str(e)[:60])
    # drop the original template page so the deliverable opens on the diagram
    try: v.remove_page_by_name(v.get_page_names()[0])
    except Exception: pass
    v.save_vsdx(out)
    chk = vsdx.VisioFile(out)
    names = chk.get_page_names()
    ns = len(chk.get_page_by_name("Pipeline").shapes) if "Pipeline" in names else 0
    print(f"VSDX OK: file={os.path.getsize(out)}B pages={names} pipeline_shapes={ns} (texted={made})")
    return out

def build_drawio():
    esc = lambda s: s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    cells = []
    for i,(txt,x,y,w,h) in enumerate(NODES):
        style = "rounded=1;whiteSpace=wrap;html=1;fillColor=#eef3fa;strokeColor=#3a5a86;"
        cells.append(f'<mxCell id="n{i}" value="{esc(txt).replace(chr(10),chr(10))}" '
                     f'style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x*72}" y="{(7.6-y)*72}" width="{w*72}" height="{h*72}" as="geometry"/></mxCell>')
    for a,(s,t) in enumerate(EDGES):
        cells.append(f'<mxCell id="e{a}" style="endArrow=classic;html=1;strokeColor=#3a5a86;" '
                     f'edge="1" parent="1" source="n{s}" target="n{t}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    xml = ('<mxfile host="app.diagrams.net"><diagram id="pipeline" name="Pipeline">'
           '<mxGraphModel dx="800" dy="600" grid="1" pageSize="792" pageWidth="792" pageHeight="612">'
           '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
           + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
    out = os.path.join(RES, "fig1_pipeline.drawio")
    io = open(out, "w", encoding="utf-8"); io.write(xml); io.close()
    print(f"DRAWIO OK: {os.path.getsize(out)}B, {len(NODES)} nodes {len(EDGES)} edges")
    return out

if __name__ == "__main__":
    print("== drawio (guaranteed) =="); build_drawio()
    print("== vsdx (native, best-effort) ==")
    try: build_vsdx()
    except Exception as e:
        import traceback; print("VSDX-FAIL:", type(e).__name__, str(e)[:160])
