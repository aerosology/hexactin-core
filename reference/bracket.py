"""A test part of our own: the block a bracket is made from, with a blind hole for a loaded pin and two holes for screws, as STEP and STL."""
import gmsh
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
o = gmsh.model.occ
block = o.addBox(0, 0, 0, 80, 50, 60)
holes = [(3, o.addCylinder(0, 25, 42, 20, 0, 0, 7)), (3, o.addCylinder(50, 13, -1, 0, 0, 62, 5)), (3, o.addCylinder(50, 37, -1, 0, 0, 62, 5))]
o.cut([(3, block)], holes); o.synchronize()
gmsh.write("bracket.step")
gmsh.option.setNumber("Mesh.MeshSizeMax", 6); gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 32)
gmsh.model.mesh.generate(2); gmsh.option.setNumber("Mesh.Binary", 1); gmsh.write("bracket.stl")
print(len(gmsh.model.getEntities(2)), "faces"); gmsh.finalize()
