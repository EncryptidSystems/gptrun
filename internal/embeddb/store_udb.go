package embeddb

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/EncryptidSystems/ultimate_db"
)

const udbMagic = "UKV2"

// Open reads path, or an empty store when the file is not there yet.
// An EDB1 file is loaded and rewritten as ultimate_db.
func Open(path string) (*Store, error) {
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return &Store{path: path, scorer: NewBM25Scorer(), df: map[string]int{}}, nil
		}
		return nil, err
	}
	var magic [4]byte
	_, rerr := io.ReadFull(f, magic[:])
	f.Close()
	if rerr != nil {
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			return &Store{path: path, scorer: NewBM25Scorer(), df: map[string]int{}}, nil
		}
		return nil, rerr
	}
	switch string(magic[:]) {
	case udbMagic:
		return openUDB(path)
	case storeMagic:
		s, err := openLegacy(path)
		if err != nil {
			return nil, err
		}
		if err := s.Save(); err != nil {
			return nil, err
		}
		return s, nil
	default:
		return nil, fmt.Errorf("%s: not an embeddb store", path)
	}
}

func openUDB(path string) (*Store, error) {
	db, err := udb.Open(path, &udb.Options{ReadOnly: true})
	if err != nil {
		return nil, err
	}
	defer db.Close()
	s := &Store{path: path, scorer: NewBM25Scorer(), df: map[string]int{}}
	err = db.View(func(tx *udb.Txn) error {
		meta, err := tx.Bucket([]byte("meta"))
		if err != nil {
			return err
		}
		mb, err := meta.Get([]byte("model"))
		if err != nil && !errors.Is(err, udb.ErrNotFound) {
			return err
		}
		s.Model = string(mb)
		rawDim, err := meta.Get([]byte("dim"))
		if err != nil && !errors.Is(err, udb.ErrNotFound) {
			return err
		}
		if len(rawDim) >= 4 {
			s.Dim = int(binary.LittleEndian.Uint32(rawDim))
		}
		chunks, err := tx.Bucket([]byte("chunk"))
		if errors.Is(err, udb.ErrNotFound) {
			return nil
		}
		if err != nil {
			return err
		}
		return chunks.Ascend(func(k, v []byte) error {
			if len(k) != 8 {
				return fmt.Errorf("%s: chunk key", path)
			}
			c, err := unmarshalChunk(binary.BigEndian.Uint64(k), s.Dim, v)
			if err != nil {
				return fmt.Errorf("%s: %v", path, err)
			}
			s.chunks = append(s.chunks, c)
			return nil
		})
	})
	if err != nil {
		return nil, err
	}
	s.reindex()
	return s, nil
}

// saveUDB writes every chunk. The caller holds s.mu.
func (s *Store) saveUDB() error {
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.Remove(tmp); err != nil && !os.IsNotExist(err) {
		return err
	}
	db, err := udb.Open(tmp, nil)
	if err != nil {
		return err
	}
	err = db.Update(func(tx *udb.Txn) error {
		meta, err := tx.CreateBucket([]byte("meta"))
		if err != nil {
			return err
		}
		if err := meta.Put([]byte("model"), []byte(s.Model), 0); err != nil {
			return err
		}
		var dim [4]byte
		binary.LittleEndian.PutUint32(dim[:], uint32(s.Dim))
		if err := meta.Put([]byte("dim"), dim[:], 0); err != nil {
			return err
		}
		chunks, err := tx.CreateBucket([]byte("chunk"))
		if err != nil {
			return err
		}
		for _, c := range s.chunks {
			key := make([]byte, 8)
			binary.BigEndian.PutUint64(key, c.ID)
			val, err := marshalChunk(c)
			if err != nil {
				return err
			}
			if err := chunks.Put(key, val, 0); err != nil {
				return err
			}
		}
		return nil
	})
	cerr := db.Close()
	if err != nil {
		os.Remove(tmp)
		return err
	}
	if cerr != nil {
		os.Remove(tmp)
		return cerr
	}
	if err := os.Remove(s.path); err != nil && !os.IsNotExist(err) {
		os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, s.path); err != nil {
		return err
	}
	return nil
}

func marshalChunk(c Chunk) ([]byte, error) {
	if len(c.Source) > math.MaxUint32 || len(c.Text) > math.MaxUint32 || len(c.Fact) > math.MaxUint32 {
		return nil, fmt.Errorf("chunk field too long")
	}
	var buf bytes.Buffer
	writeBytes := func(b []byte) {
		var n [4]byte
		binary.LittleEndian.PutUint32(n[:], uint32(len(b)))
		buf.Write(n[:])
		buf.Write(b)
	}
	writeBytes([]byte(c.Source))
	writeBytes([]byte(c.Text))
	raw := make([]byte, len(c.Vec)*4)
	for i, v := range c.Vec {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	buf.Write(raw)
	writeBytes(c.Fact)
	return buf.Bytes(), nil
}

func unmarshalChunk(id uint64, dim int, b []byte) (Chunk, error) {
	source, b, err := takeBytes(b)
	if err != nil {
		return Chunk{}, err
	}
	text, b, err := takeBytes(b)
	if err != nil {
		return Chunk{}, err
	}
	need := dim * 4
	if dim < 0 || len(b) < need {
		return Chunk{}, fmt.Errorf("short vector")
	}
	vec := make([]float32, dim)
	for i := range vec {
		vec[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	b = b[need:]
	fact, b, err := takeBytes(b)
	if err != nil {
		return Chunk{}, err
	}
	if len(b) != 0 {
		return Chunk{}, fmt.Errorf("trailing chunk bytes")
	}
	return Chunk{ID: id, Source: string(source), Text: string(text), Vec: vec, Fact: fact}, nil
}

func takeBytes(b []byte) ([]byte, []byte, error) {
	if len(b) < 4 {
		return nil, nil, io.ErrUnexpectedEOF
	}
	n := binary.LittleEndian.Uint32(b[:4])
	b = b[4:]
	if uint32(len(b)) < n {
		return nil, nil, io.ErrUnexpectedEOF
	}
	out := append([]byte(nil), b[:n]...)
	return out, b[n:], nil
}
