"""A test part of our own: an angle bracket with a boss and two holes, as STEP and STL."""
import gmsh, sys
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
o = gmsh.model.occ
base = o.addBox(0, 0, 0, 80, 50, 10); wall = o.addBox(0, 0, 0, 10, 50, 60)
boss = o.addCylinder(0, 25, 42, 18, 0, 0, 13)
body, _ = o.fuse([(3, base)], [(3, wall), (3, boss)])
holes = [(3, o.addCylinder(-1, 25, 42, 30, 0, 0, 7)), (3, o.addCylinder(50, 13, -1, 0, 0, 12, 5)), (3, o.addCylinder(50, 37, -1, 0, 0, 12, 5))]
o.cut(body, holes); o.synchronize()
gmsh.write("bracket.step")
gmsh.option.setNumber("Mesh.MeshSizeMax", 6); gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 32)
gmsh.model.mesh.generate(2); gmsh.option.setNumber("Mesh.Binary", 1); gmsh.write("bracket.stl")
print(len(gmsh.model.getEntities(2)), "faces"); gmsh.finalize()
