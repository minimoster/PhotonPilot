package controlplane

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestJSONBodyLimit(t *testing.T) {
	const limit = 8
	for _, tc := range []struct {
		name, body string
		want       int
	}{
		{"exact", "{}      ", 200},
		{"oversized value", "{       }", 413},
		{"oversized whitespace", "{}       ", 413},
		{"empty", "", 400},
		{"second value", "{}{}", 400},
		{"garbage", "{} x", 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(tc.body))
			r.ContentLength = -1
			w := httptest.NewRecorder()
			ok := decode(w, r, &struct{}{}, limit)
			if ok != (tc.want == 200) || w.Code != tc.want {
				t.Fatalf("decode=%v status=%d, want status=%d", ok, w.Code, tc.want)
			}
		})
	}
}

func TestDeclaredJSONBodyOverLimit(t *testing.T) {
	r := httptest.NewRequest(http.MethodPost, "/", strings.NewReader("{}{}     "))
	w := httptest.NewRecorder()
	if decode(w, r, &struct{}{}, 8) || w.Code != 413 {
		t.Fatalf("status=%d, want 413", w.Code)
	}
}
