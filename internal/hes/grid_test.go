package hes

import "testing"

func TestGridIsABoundedLattice(t *testing.T) {
	const side = 4
	g, err := Grid(side, 80, 120, 7)
	if err != nil {
		t.Fatal(err)
	}
	if g.N != side*side {
		t.Fatalf("N %d", g.N)
	}
	if len(g.Edges) != 2*side*(side-1) {
		t.Fatalf("edges %d", len(g.Edges))
	}
	for _, w := range g.W {
		if w < 80 || w > 120 {
			t.Fatalf("weight %d", w)
		}
	}
	deg := make([]int, g.N)
	for _, e := range g.Edges {
		deg[e[0]]++
		deg[e[1]]++
	}
	if deg[g.Vertex([]int{0, 0})] != 2 || deg[g.Vertex([]int{side - 1, side - 1})] != 2 {
		t.Fatalf("corners %d %d", deg[0], deg[g.N-1])
	}
	if deg[g.Vertex([]int{1, 1})] != 4 {
		t.Fatalf("interior %d", deg[g.Vertex([]int{1, 1})])
	}
	d := g.Distances(0, nil)
	back := g.Distances(g.N-1, nil)
	for v := range d {
		if d[v] != back[0] && v == g.N-1 {
			t.Fatal("distance not symmetric")
		}
		if d[v] <= 0 && v != 0 {
			t.Fatalf("vertex %d distance %d", v, d[v])
		}
	}
	g2, err := Grid(side, 80, 120, 7)
	if err != nil {
		t.Fatal(err)
	}
	for i := range g.W {
		if g.W[i] != g2.W[i] {
			t.Fatal("seed did not rebuild the weights")
		}
	}
	if _, err := Grid(0, 80, 120, 1); err == nil {
		t.Fatal("side 0")
	}
}
