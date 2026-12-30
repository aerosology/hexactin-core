# From a file to a part with forces

[Overview](../ARCHITECTURE.md)

## Reading the file

The core reads three kinds of files:

| File | What it contains | Good to know |
|---|---|---|
| STL | Only triangles on the surface | The core has to find the faces itself. |
| STEP | The exact shape from a CAD program | Brings its own faces. Only in the browser, not on the command line. |
| Mesh files, such as Gmsh or Abaqus | The part, already divided into cells | The core computes on these cells. |

## Finding faces

A hole in an STL file is just many small triangles. To let you select "the hole", the core groups triangles: neighbors belong to the same face
if the angle between them is small. The limit is 30° on the command line and can be changed.

Supports and forces remember their triangles, not the number of the face. The numbers change with the angle, the triangles do not.

## Repairing a surface

Some files have gaps, doubled triangles or missing pieces. If the page asks for it, the core closes what has a clear solution and reports what
it changed. What it cannot repair stays in the report.

## What you can put on a face

| Condition | What it does |
|---|---|
| Support | Holds the face, in all directions or only in some. |
| Force | Pushes or pulls on the face. |
| Spring | Holds the face, but gives way a little. |
| Bolt | A loose bolt in a hole. Its head and nut can only push, never pull. |
| Solid zone | Material that has to stay. |
| Void zone | Space that has to stay empty. |
| Output | For mechanisms: the face that is meant to move. |

A condition can also cover only a part of its face: a circle on a flat side, or some of the depth of a hole. The core cuts the triangles
exactly at that border, so the size of the cells does not change where the force acts.

---

Details: [notes on files, faces and conditions](../notes/parts.md)
