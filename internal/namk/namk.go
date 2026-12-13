// Package namk is neuron-addressable modular knowledge.
//
// A fact is a sparse set of trit writes. Retrieval returns the fact.
// Each write is added to the addressed key or value neuron by the balanced
// ternary carry rule, then the magnitude is clamped to a pole-aligned bound.
// The base weights are not modified. The context window is not used.
package namk

import (
	"archive/zip"
	"encoding/json"
	"encoding/xml"
	"hash/fnv"
	"io"
	"math"
	"regexp"
	"sort"
	"strings"
)

// Trit is one balanced-ternary digit. T is −1.
type Trit = int8

const (
	T            Trit = -1
	DefaultBound      = 63 // the worked family member, ±63π
)

// Family is the pole-aligned bounds: n ≡ 3 (mod 6), n > 0.
// Both rails ±nπ sit on the south pole, the origin on the north pole,
// and the midpoints ±nπ/2 on the equatorial extrema.
func Family(n int) bool { return n > 0 && n%6 == 3 }

// Canon is n when it is in the family, otherwise the next member at or above n.
// Values below 3 canon to 3.
func Canon(n int) int {
	if Family(n) {
		return n
	}
	if n < 3 {
		return 3
	}
	r := n % 6
	add := (3 - r + 6) % 6
	if add == 0 {
		return n
	}
	return n + add
}

// Next is the family member after n. The family is closed under addition of 6.
func Next(n int) int {
	if n < 3 {
		return 3
	}
	if Family(n) {
		return n + 6
	}
	return Canon(n)
}

// Rails are the south-pole rails ±nπ for the canon of n.
func Rails(n int) (lo, hi float64) {
	hi = float64(Canon(n)) * math.Pi
	return -hi, hi
}

// ClampPhase clamps x onto [−nπ, nπ]. The endpoints are the south pole.
func ClampPhase(x float64, n int) float64 {
	lo, hi := Rails(n)
	if x > hi {
		return hi
	}
	if x < lo {
		return lo
	}
	return x
}

// Snap moves x to the nearest pole of the bound: ±nπ, ±nπ/2, or 0.
func Snap(x float64, n int) float64 {
	lo, hi := Rails(n)
	poles := [...]float64{lo, lo / 2, 0, hi / 2, hi}
	best, bestd := poles[0], math.Abs(x-poles[0])
	for _, p := range poles[1:] {
		if d := math.Abs(x - p); d < bestd {
			best, bestd = p, d
		}
	}
	return best
}

// AddDigit is the combinational carry rule.
// Carry magnitude stays 1. A carry lives only while the local digit matches it,
// and it dies on a 0 or an opposite digit.
func AddDigit(d, cin Trit) (dout, cout Trit) {
	switch int(d) + int(cin) {
	case 2:
		return T, 1
	case -2:
		return 1, T
	default:
		return d + cin, 0
	}
}

// Add is the sum of two little-endian balanced-ternary numbers.
// It does not modify a or b. Negation commutes with this sum: the digit flip
// is applied before or after the add.
func Add(a, b []Trit) []Trit {
	n := len(a)
	if len(b) > n {
		n = len(b)
	}
	out := make([]Trit, 0, n+1)
	var cin Trit
	for i := 0; i < n; i++ {
		var da, db Trit
		if i < len(a) {
			da = a[i]
		}
		if i < len(b) {
			db = b[i]
		}
		s, c1 := AddDigit(da, db)
		s, c2 := AddDigit(s, cin)
		out = append(out, s)
		cin = c1 + c2
	}
	if cin != 0 {
		out = append(out, cin)
	}
	return trim(out)
}

// Neg is a digit flip. It does not modify a.
func Neg(a []Trit) []Trit {
	o := make([]Trit, len(a))
	for i, d := range a {
		o[i] = -d
	}
	return o
}

// Encode writes v little-endian. The low digit is index 0.
func Encode(v int) []Trit {
	if v == 0 {
		return []Trit{0}
	}
	var d []Trit
	for v != 0 {
		r := v % 3
		v = v / 3
		if r < 0 {
			r += 3
			v--
		}
		if r == 2 {
			d = append(d, T)
			v++
			continue
		}
		d = append(d, Trit(r))
	}
	return d
}

// Value reads a little-endian balanced-ternary number.
func Value(d []Trit) int {
	n := 0
	p := 1
	for _, t := range d {
		n += int(t) * p
		p *= 3
	}
	return n
}

// Format prints digits most-significant first. −1 is T.
func Format(d []Trit) string {
	d = trim(d)
	if len(d) == 0 {
		return "0"
	}
	var b strings.Builder
	for i := len(d) - 1; i >= 0; i-- {
		switch d[i] {
		case T:
			b.WriteByte('T')
		case 1:
			b.WriteByte('1')
		default:
			b.WriteByte('0')
		}
	}
	return b.String()
}

func trim(d []Trit) []Trit {
	i := len(d)
	for i > 1 && d[i-1] == 0 {
		i--
	}
	return d[:i]
}

// Site is one trit written onto one neuron of a key or value projection.
type Site struct {
	Layer  int    `json:"layer"`
	Neuron int    `json:"neuron"`
	Proj   string `json:"proj"`
	Trit   Trit   `json:"trit"`
}

// Fact is the adapter for one retrieved fact: a bound and a set of sites.
type Fact struct {
	ID    string `json:"id,omitempty"`
	Bound int    `json:"bound,omitempty"`
	Text  string `json:"text,omitempty"`
	Sites []Site `json:"sites,omitempty"`
}

// Pattern is the trit spelling of id under the bound, clamped into ±bound.
func Pattern(id string, bound int) []Trit {
	bound = Canon(bound)
	h := fnv.New64a()
	_, _ = h.Write([]byte(id))
	span := 2*bound + 1
	v := int(h.Sum64()%uint64(span)) - bound
	return Encode(v)
}

// Compose is the union of the facts' sites. The same site once is kept once.
// The bound is the largest canon bound among the facts.
func Compose(facts []Fact) Fact {
	if len(facts) == 0 {
		return Fact{}
	}
	seen := map[Site]bool{}
	var sites []Site
	bound := 0
	var ids []string
	for _, f := range facts {
		if c := Canon(f.Bound); c > bound {
			bound = c
		}
		if f.ID != "" {
			ids = append(ids, f.ID)
		}
		for _, s := range f.Sites {
			s.Proj = normProj(s.Proj)
			if s.Trit == 0 || (s.Trit != 1 && s.Trit != T) {
				continue
			}
			if seen[s] {
				continue
			}
			seen[s] = true
			sites = append(sites, s)
		}
	}
	if bound == 0 {
		bound = DefaultBound
	}
	sort.Slice(sites, func(i, j int) bool { return siteLess(sites[i], sites[j]) })
	return Fact{ID: strings.Join(ids, "+"), Bound: bound, Sites: sites}
}

// Without removes drop's sites from base. Removal is set difference.
func Without(base, drop Fact) Fact {
	dropSet := map[Site]bool{}
	for _, s := range drop.Sites {
		s.Proj = normProj(s.Proj)
		dropSet[s] = true
	}
	var sites []Site
	for _, s := range base.Sites {
		s.Proj = normProj(s.Proj)
		if dropSet[s] {
			continue
		}
		sites = append(sites, s)
	}
	return Fact{ID: base.ID, Bound: base.Bound, Text: base.Text, Sites: sites}
}

func siteLess(a, b Site) bool {
	if a.Layer != b.Layer {
		return a.Layer < b.Layer
	}
	if a.Proj != b.Proj {
		return a.Proj < b.Proj
	}
	if a.Neuron != b.Neuron {
		return a.Neuron < b.Neuron
	}
	return a.Trit < b.Trit
}

func normProj(p string) string {
	switch strings.ToLower(strings.TrimSpace(p)) {
	case "v", "value":
		return "v"
	default:
		return "k"
	}
}

// Uses reports that some site lands on this layer. layer is taken modulo
// nLayers when the fact was numbered past the model.
func (f Fact) Uses(layer, nLayers int) bool {
	if nLayers <= 0 || layer < 0 {
		return false
	}
	for _, s := range f.Sites {
		if s.Layer >= 0 && s.Layer%nLayers == layer && (s.Trit == 1 || s.Trit == T) {
			return true
		}
	}
	return false
}

// Inject adds the fact's trits to the key and value rows of layer.
// A neuron's digit is the sign of its current value. The trit is added with
// the carry rule, toward higher neuron indexes. Magnitude is kept. A zero
// cell that receives a trit is written as ±1. Written magnitudes are clamped
// to the family rails. Cells the carry does not change are left bit for bit.
// k and v are the projection rows. The model's weights are not an argument.
func Inject(k, v []float32, f Fact, layer, nLayers int) bool {
	if nLayers <= 0 || !f.Uses(layer, nLayers) {
		return false
	}
	var sites []Site
	for _, s := range f.Sites {
		if s.Layer < 0 || s.Layer%nLayers != layer {
			continue
		}
		if s.Trit != 1 && s.Trit != T {
			continue
		}
		s.Proj = normProj(s.Proj)
		sites = append(sites, s)
	}
	sort.SliceStable(sites, func(i, j int) bool { return siteLess(sites[i], sites[j]) })
	bound := f.Bound
	if bound == 0 {
		bound = DefaultBound
	}
	changed := applyRow(k, sites, "k", bound)
	return applyRow(v, sites, "v", bound) || changed
}

func applyRow(row []float32, sites []Site, proj string, bound int) bool {
	digits := make([]Trit, len(row))
	for i, x := range row {
		digits[i] = sign(x)
	}
	any := false
	for _, s := range sites {
		if s.Proj != proj || s.Neuron < 0 || s.Neuron >= len(digits) {
			continue
		}
		addAt(digits, s.Neuron, s.Trit)
		any = true
	}
	if !any {
		return false
	}
	_, hi := Rails(bound)
	lim := float32(hi)
	changed := false
	for i, d := range digits {
		if d == sign(row[i]) {
			continue
		}
		if d == 0 {
			row[i] = 0
			changed = true
			continue
		}
		mag := float32(math.Abs(float64(row[i])))
		if mag == 0 {
			mag = 1
		}
		if mag > lim {
			mag = lim
		}
		row[i] = mag * float32(d)
		changed = true
	}
	return changed
}

func sign(x float32) Trit {
	if x > 0 {
		return 1
	}
	if x < 0 {
		return T
	}
	return 0
}

func addAt(d []Trit, at int, trit Trit) {
	s, cin := AddDigit(d[at], trit)
	d[at] = s
	for i := at + 1; i < len(d) && cin != 0; i++ {
		d[i], cin = AddDigit(d[i], cin)
	}
}

// Blob is the adapter without the passage text.
func (f Fact) Blob() ([]byte, error) {
	type blob struct {
		ID    string `json:"id,omitempty"`
		Bound int    `json:"bound,omitempty"`
		Sites []Site `json:"sites,omitempty"`
	}
	return json.Marshal(blob{ID: f.ID, Bound: f.Bound, Sites: f.Sites})
}

// Decode reads an adapter blob. ok is false when the blob has no sites.
func Decode(b []byte) (Fact, bool) {
	if len(b) == 0 {
		return Fact{}, false
	}
	var f Fact
	if json.Unmarshal(b, &f) != nil || len(f.Sites) == 0 {
		return Fact{}, false
	}
	if f.Bound == 0 {
		f.Bound = DefaultBound
	}
	f.Bound = Canon(f.Bound)
	return f, true
}

// ParseLine reads one JSON fact. A line with no sites is not a fact.
func ParseLine(raw string) (Fact, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" || raw[0] != '{' {
		return Fact{}, false
	}
	var f Fact
	if json.Unmarshal([]byte(raw), &f) != nil || len(f.Sites) == 0 {
		return Fact{}, false
	}
	if f.Bound == 0 {
		f.Bound = DefaultBound
	}
	f.Bound = Canon(f.Bound)
	if strings.TrimSpace(f.Text) == "" {
		f.Text = f.ID
	}
	return f, true
}

var headingRE = regexp.MustCompile(`^(?:Abstract|\d+(?:\.\d+)*\.?\s+\S.*)$`)

// FromNote splits a technical note into one fact per heading.
// Section i is layer i. Even sections write the key projection, odd sections
// the value projection. The trit pattern is the section id under DefaultBound.
func FromNote(text string) []Fact {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")
	lines := strings.Split(text, "\n")
	type sec struct{ title, body string }
	var secs []sec
	var cur *sec
	flush := func() {
		if cur == nil {
			return
		}
		title := strings.TrimSpace(cur.title)
		body := strings.TrimSpace(cur.body)
		if title == "" && body == "" {
			cur = nil
			return
		}
		if title == "" {
			title = "note"
		}
		secs = append(secs, sec{title, body})
		cur = nil
	}
	for _, line := range lines {
		t := strings.TrimSpace(line)
		if t == "End of note." || t == "End of note" {
			continue
		}
		if headingRE.MatchString(t) {
			flush()
			cur = &sec{title: t}
			continue
		}
		if cur == nil {
			cur = &sec{title: "title"}
		}
		cur.body += line + "\n"
	}
	flush()
	var out []Fact
	for i, s := range secs {
		id := slug(s.title)
		if id == "" {
			id = "section"
		}
		text := strings.TrimSpace(s.title + "\n" + s.body)
		proj := "k"
		if i%2 == 1 {
			proj = "v"
		}
		digits := Pattern(id, DefaultBound)
		var sites []Site
		for n, tr := range digits {
			if tr == 0 {
				continue
			}
			sites = append(sites, Site{Layer: i, Neuron: n, Proj: proj, Trit: tr})
		}
		if len(sites) == 0 {
			sites = []Site{{Layer: i, Neuron: 0, Proj: proj, Trit: 1}}
		}
		out = append(out, Fact{ID: id, Bound: DefaultBound, Text: text, Sites: sites})
	}
	return out
}

func slug(s string) string {
	s = strings.ToLower(s)
	var b strings.Builder
	dash := false
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
			dash = false
			continue
		}
		if !dash && b.Len() > 0 {
			b.WriteByte('-')
			dash = true
		}
	}
	return strings.Trim(b.String(), "-")
}

// DocxText reads word/document.xml paragraphs from a .docx file.
func DocxText(path string) (string, error) {
	z, err := zip.OpenReader(path)
	if err != nil {
		return "", err
	}
	defer z.Close()
	var doc *zip.File
	for _, f := range z.File {
		if f.Name == "word/document.xml" {
			doc = f
			break
		}
	}
	if doc == nil {
		return "", io.ErrUnexpectedEOF
	}
	rc, err := doc.Open()
	if err != nil {
		return "", err
	}
	defer rc.Close()
	return docxParagraphs(rc)
}

func docxParagraphs(r io.Reader) (string, error) {
	dec := xml.NewDecoder(r)
	var b, para strings.Builder
	inT := false
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", err
		}
		switch t := tok.(type) {
		case xml.StartElement:
			switch t.Name.Local {
			case "t":
				inT = true
			case "tab":
				para.WriteByte('\t')
			case "br", "cr":
				para.WriteByte('\n')
			}
		case xml.EndElement:
			switch t.Name.Local {
			case "t":
				inT = false
			case "p":
				b.WriteString(strings.TrimRight(para.String(), " \t"))
				b.WriteByte('\n')
				para.Reset()
			}
		case xml.CharData:
			if inT {
				para.Write([]byte(t))
			}
		}
	}
	return b.String(), nil
}
