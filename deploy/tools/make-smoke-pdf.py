"""Write a synthetic one-page OCR PDF without any external resources."""

from pathlib import Path
import sys


def main():
    path = Path(sys.argv[1])
    contents = b"BT /F1 32 Tf 72 700 Td (OCR OFFLINE SMOKE 123) Tj ET\n"
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(contents) + contents + b"endstream",
    )
    data = b"%PDF-1.4\n"
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n" % index + obj + b"\nendobj\n"
    start_xref = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    data += b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start_xref
    with path.open("xb") as file:
        file.write(data)


if __name__ == "__main__":
    main()
