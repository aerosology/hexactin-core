"""Writes the mesh files of this directory with the programs that define the formats: Gmsh 5.0.0, VTK 9.7.3, meshio 5.3.5.

python make.py <directory>
"""
import sys
import gmsh, meshio, numpy as np, vtk
out = sys.argv[1]
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)

def groups(names=True):
    for dim, name in ((3, "solid part"), (2, "clamped"), ):
        ents = gmsh.model.getEntities(dim)
        if dim == 2:
            ents = [e for e in ents if abs(gmsh.model.occ.getCenterOfMass(2, e[1])[0]) < 1e-9]
        t = gmsh.model.addPhysicalGroup(dim, [e[1] for e in ents], 7 + dim)
        gmsh.model.setPhysicalName(dim, t, name)
    c = [e[1] for e in gmsh.model.getEntities(0) if gmsh.model.getValue(0, e[1], []) [0] > 1.9]
    t = gmsh.model.addPhysicalGroup(0, c, 3); gmsh.model.setPhysicalName(0, t, "corners")
    vols = gmsh.model.getEntities(3)
    t = gmsh.model.addPhysicalGroup(3, [vols[-1][1]], 20); gmsh.model.setPhysicalName(3, t, "last")

# 1: box 2 x 1 x 1 of two boxes, tetrahedra
o = gmsh.model.occ
gmsh.model.add("tet")
a = o.addBox(0,0,0,1,1,1); b = o.addBox(1,0,0,1,1,1); o.fragment([(3,a)],[(3,b)]); o.synchronize(); groups()
gmsh.option.setNumber("Mesh.MeshSizeMin", .5); gmsh.option.setNumber("Mesh.MeshSizeMax", .5); gmsh.model.mesh.generate(3)
def save(stem):
    for v, b, n in ((4.1,0,"41-text"),(4.1,1,"41-binary"),(2.2,0,"22-text"),(2.2,1,"22-binary")):
        gmsh.option.setNumber("Mesh.MshFileVersion", v); gmsh.option.setNumber("Mesh.Binary", b); gmsh.write(f"{out}/{stem}-{n}.msh")
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.option.setNumber("Mesh.SaveGroupsOfNodes", 1); gmsh.write(f"{out}/{stem}.inp"); 
    gmsh.write(f"{out}/{stem}.bdf"); gmsh.write(f"{out}/{stem}-gmsh.vtk")
save("tet")
gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
gmsh.write(f"{out}/tet-quadratic.msh")
# 2: hexahedra and prisms by extrusion
gmsh.model.add("ext")
r1 = o.addRectangle(0,0,0,1,1); r2 = o.addRectangle(1,0,0,1,1); o.fragment([(2,r1)],[(2,r2)])
o.extrude([(2,1),(2,2)],0,0,1,numElements=[2],recombine=True); o.synchronize(); groups()
gmsh.model.mesh.setTransfiniteSurface(1); 
for c in gmsh.model.getBoundary([(2,1)], oriented=False): gmsh.model.mesh.setTransfiniteCurve(c[1], 3)
gmsh.model.mesh.setRecombine(2,1); gmsh.model.mesh.generate(3); save("hex-prism")
# the bracket of the fixtures, coarse, with 20 pieces around a full circle
gmsh.model.add("bracket"); o.importShapes(f"{sys.path[0]}/../../../../fixtures/geometry/bracket.step"); o.synchronize()
gmsh.model.addPhysicalGroup(3, [e[1] for e in gmsh.model.getEntities(3)])
for name, value in (("MeshSizeMin", 3), ("MeshSizeMax", 6), ("MeshSizeFromCurvature", 20), ("MshFileVersion", 4.1), ("Binary", 1)):
    gmsh.option.setNumber(f"Mesh.{name}", value)
gmsh.model.mesh.generate(3); gmsh.write(f"{out}/bracket.msh")
gmsh.finalize()

# 3: all four types by hand: one hexahedron, one prism, one pyramid, two tetrahedra
P = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1],   # hexahedron
              [2,0,0],[2,0,1],                                                   # prism behind x=1 (edge at y=0)
              [.5,.5,2],                                                         # pyramid on top
              [1.5,.5,2],[-1,-1,-1.]])
cells = [(12,[0,1,2,3,4,5,6,7]), (13,[1,8,2,5,9,6]), (14,[4,5,6,7,10]), (10,[5,6,10,11]), (10,[5,9,6,11])]
g = vtk.vtkUnstructuredGrid(); pts = vtk.vtkPoints(); pts.SetDataTypeToDouble()
for p in P: pts.InsertNextPoint(*p)
g.SetPoints(pts)
for t, n in cells: g.InsertNextCell(t, len(n), n)
g.InsertNextCell(9, 4, [0,3,2,1])
m = vtk.vtkIntArray(); m.SetName("material")
for x in (1,1,2,2,2,5): m.InsertNextValue(x)
g.GetCellData().AddArray(m)
t = vtk.vtkDoubleArray(); t.SetName("heat")
for i in range(6): t.InsertNextValue(i*.5)
g.GetCellData().AddArray(t)
u = vtk.vtkDoubleArray(); u.SetName("move"); u.SetNumberOfComponents(3)
for i in range(13): u.InsertNextTuple3(i,0,0)
g.GetPointData().SetVectors(u)
w = vtk.vtkXMLUnstructuredGridWriter
for name, mode, comp, enc in (("text",w.Ascii,0,0),("base64",w.Binary,0,1),("base64-zlib",w.Binary,1,1),("appended-raw",w.Appended,0,0),("appended-raw-zlib",w.Appended,1,0),("appended-base64",w.Appended,0,1),("appended-base64-zlib",w.Appended,1,1),("lz4",w.Appended,2,0)):
    x = w(); x.SetFileName(f"{out}/mixed-{name}.vtu"); x.SetInputData(g); x.SetDataMode(mode); x.SetEncodeAppendedData(enc)
    x.SetCompressorTypeToNone() if comp==0 else x.SetCompressorTypeToZLib() if comp==1 else x.SetCompressorTypeToLZ4()
    if name == "base64-zlib": x.SetHeaderTypeToUInt32(); x.SetBlockSize(64) if hasattr(x,'SetBlockSize') else None
    x.Write()
for v, vn in ((42,"4"),(51,"5")):
    for b, bn in ((0,"text"),(1,"binary")):
        x = vtk.vtkUnstructuredGridWriter(); x.SetFileName(f"{out}/mixed-{vn}-{bn}.vtk"); x.SetInputData(g); x.SetFileVersion(v)
        x.SetFileTypeToBinary() if b else x.SetFileTypeToASCII(); x.Write()
M = meshio.Mesh(P, [("hexahedron",[cells[0][1]]),("wedge",[cells[1][1]]),("pyramid",[cells[2][1]]),("tetra",[cells[3][1],cells[4][1]])],
  cell_data={"material":[np.array([1]),np.array([1]),np.array([2]),np.array([2,2])]})
M.write(f"{out}/mixed-meshio.vtu"); 
M.write(f"{out}/mixed-meshio.bdf", file_format="nastran")
