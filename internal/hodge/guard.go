package hodge

// rewind drops tokens written at and after at.
// Attention reads positions 0..pos, so the next turn does not see them.
func (d *dialog) rewind(at int) {
	if d == nil || at < 0 || at > d.pos {
		return
	}
	d.pos = at
	if at <= len(d.ids) {
		d.ids = d.ids[:at]
	}
	d.lg = nil
}
