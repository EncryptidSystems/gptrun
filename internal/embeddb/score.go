package embeddb

import "math"

// BM25Scorer is the ultimate_db scorer. The constants and the formula are
// that package's BM25Scorer, kept here so retrieval does not import the kernel.
type BM25Scorer struct {
	k1 float64
	b  float64
}

func NewBM25Scorer() *BM25Scorer {
	return &BM25Scorer{
		k1: 1.2,
		b:  0.75,
	}
}

func (s *BM25Scorer) Score(tf, docLen, avgDocLen float64, totalDocs, docFreq int) float64 {
	if tf <= 0 || totalDocs <= 0 {
		return 0
	}

	if docFreq <= 0 {
		docFreq = 1
	}

	if avgDocLen <= 0 {
		avgDocLen = 1
	}

	if docLen <= 0 {
		docLen = 1
	}

	// Lucene IDF: ln(1 + (N - n + 0.5) / (n + 0.5)).
	// When n > N the value is negative. A negative weight inverts the term:
	// documents that contain it lose to documents that do not. Clamp it.
	numerator := float64(totalDocs-docFreq) + 0.5
	denominator := float64(docFreq) + 0.5
	idf := math.Log(1 + (numerator / denominator))
	if idf < 0 || math.IsNaN(idf) {
		idf = 0
	}

	lengthNorm := 1 - s.b + s.b*(docLen/avgDocLen)
	tfNorm := (tf * (s.k1 + 1)) / (tf + s.k1*lengthNorm)

	return idf * tfNorm
}

// once keeps the first copy of each term. BM25 already saturates the document
// frequency. Counting a query word again adds the whole term weight again,
// so a long question full of one common word outranks a short exact passage.
func once(terms []string) []string {
	if len(terms) < 2 {
		return terms
	}
	seen := make(map[string]struct{}, len(terms))
	out := make([]string, 0, len(terms))
	for _, t := range terms {
		if _, ok := seen[t]; ok {
			continue
		}
		seen[t] = struct{}{}
		out = append(out, t)
	}
	return out
}
