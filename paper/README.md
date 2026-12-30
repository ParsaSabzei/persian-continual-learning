# Paper and source

[Read the report](report.pdf) · [Edit the manuscript](main.tex)

All nine figures are included as vector PDFs. The bundled IBM Plex Sans and Lora fonts have their corresponding OFL files in the fonts directory. Latin Modern is provided by TeX Live.

From this directory, compile with XeLaTeX twice to resolve cross-references.

```bash
xelatex main.tex
xelatex main.tex
```

The local build produces main.pdf. The reviewed PDF is named report.pdf. Bibliography entries are embedded. The text and tables describe the original experimental snapshot and do not update automatically when changing data.

To rebuild the figures, run the CPU workflow in the root README with the PDF output format and copy the nine generated PDFs from the root figures directory to paper/figures.
