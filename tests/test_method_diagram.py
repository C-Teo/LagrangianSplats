from analysis.method_diagram import method_diagram


def test_method_diagram_writes_png_and_pdf(tmp_path):
    out = tmp_path / 'm.png'
    method_diagram(out)
    assert out.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    assert out.with_suffix('.pdf').read_bytes()[:4] == b'%PDF'
