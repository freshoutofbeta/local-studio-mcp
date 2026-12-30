/* tinyasr-cli: transcribe an audio/video file with tinyasr (file API) and write text, word timestamps JSON, SRT, VTT
 * and (when tinypar is loaded) paragraph Markdown.
 *
 * Audio is decoded by ffmpeg (fork/exec, no shell) to 16 kHz mono float32. Language: a code, or "auto" (tinylid picks
 * among the languages of the available .tzf models). Diagnostics go to stderr; a JSON summary goes to stdout (or to
 * --json FILE).
 *
 * Build: see CLI.md. Licence of tinyasr: Apache-2.0. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "tinyasr.h"
#include "tinylid.h"

#define SR 16000

/* ---------- small helpers ---------- */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void die(const char *fmt, const char *a) {
    fprintf(stderr, "tinyasr-cli: ");
    fprintf(stderr, fmt, a ? a : "");
    fprintf(stderr, "\n");
    exit(1);
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) die("out of memory%s", "");
    return q;
}

static char *xstrdup(const char *s) {
    char *d = strdup(s);
    if (!d) die("out of memory%s", "");
    return d;
}

static int file_exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static unsigned char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap = 1 << 20, n = 0;
    unsigned char *b = xrealloc(NULL, cap);
    size_t r;
    while ((r = fread(b + n, 1, cap - n, f)) > 0) {
        n += r;
        if (n == cap) b = xrealloc(b, cap *= 2);
    }
    fclose(f);
    *len = n;
    return b;
}

/* ---------- audio via ffmpeg ---------- */

static float *decode_audio(const char *ffmpeg, const char *path, size_t *n_out) {
    int fd[2];
    if (pipe(fd) != 0) die("pipe failed%s", "");
    pid_t pid = fork();
    if (pid < 0) die("fork failed%s", "");
    if (pid == 0) {
        dup2(fd[1], 1);
        close(fd[0]);
        close(fd[1]);
        execlp(ffmpeg, ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar",
               "16000", "-f", "f32le", "-acodec", "pcm_f32le", "-", (char *)NULL);
        fprintf(stderr, "tinyasr-cli: cannot run %s: %s\n", ffmpeg, strerror(errno));
        _exit(127);
    }
    close(fd[1]);
    size_t cap = SR * 60 * sizeof(float), n = 0;
    unsigned char *b = xrealloc(NULL, cap);
    ssize_t r;
    for (;;) {
        if (n == cap) b = xrealloc(b, cap *= 2);
        r = read(fd[0], b + n, cap - n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        n += (size_t)r;
    }
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) die("ffmpeg failed to decode %s", path);
    *n_out = n / sizeof(float);
    if (*n_out == 0) die("no audio decoded from %s", path);
    return (float *)b;
}

/* ---------- words (parsed from the library's JSON arrays) ---------- */

typedef struct {
    char *text;
    double start, end;
    int join;
} word;

static word *W = NULL;
static size_t NW = 0, CW = 0;

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    return p;
}

/* Parse a JSON string at p (pointing at '"'); returns pointer after closing quote. */
static const char *parse_string(const char *p, char **out) {
    size_t cap = 32, n = 0;
    char *s = xrealloc(NULL, cap);
    p++;
    while (*p && *p != '"') {
        unsigned c = (unsigned char)*p++;
        if (c == '\\') {
            char e = *p++;
            switch (e) {
            case 'n': c = '\n'; break;
            case 't': c = '\t'; break;
            case 'r': c = '\r'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'u': {
                unsigned cp = (unsigned)strtoul((char[]){p[0], p[1], p[2], p[3], 0}, NULL, 16);
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = (unsigned)strtoul((char[]){p[2], p[3], p[4], p[5], 0}, NULL, 16);
                    p += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                char u[4];
                int k = 0;
                if (cp < 0x80) u[k++] = (char)cp;
                else if (cp < 0x800) { u[k++] = (char)(0xC0 | cp >> 6); u[k++] = (char)(0x80 | (cp & 63)); }
                else if (cp < 0x10000) { u[k++] = (char)(0xE0 | cp >> 12); u[k++] = (char)(0x80 | ((cp >> 6) & 63)); u[k++] = (char)(0x80 | (cp & 63)); }
                else { u[k++] = (char)(0xF0 | cp >> 18); u[k++] = (char)(0x80 | ((cp >> 12) & 63)); u[k++] = (char)(0x80 | ((cp >> 6) & 63)); u[k++] = (char)(0x80 | (cp & 63)); }
                for (int i = 0; i < k; i++) {
                    if (n + 2 >= cap) s = xrealloc(s, cap *= 2);
                    s[n++] = u[i];
                }
                continue;
            }
            default: c = (unsigned char)e; break;
            }
        }
        if (n + 2 >= cap) s = xrealloc(s, cap *= 2);
        s[n++] = (char)c;
    }
    s[n] = 0;
    *out = s;
    return *p ? p + 1 : p;
}

static void parse_words(const char *json) {
    const char *p = skip_ws(json);
    if (*p != '[') return;
    p++;
    for (;;) {
        p = skip_ws(p);
        if (*p == ']' || !*p) break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') break;
        p++;
        word w = {0};
        for (;;) {
            p = skip_ws(p);
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }
            char *key;
            p = parse_string(p, &key);
            p = skip_ws(p);
            if (*p == ':') p++;
            p = skip_ws(p);
            if (*p == '"') {
                char *v;
                p = parse_string(p, &v);
                if (!strcmp(key, "text")) w.text = v; else free(v);
            } else {
                char *e;
                double d = strtod(p, &e);
                if (e == p) { /* true / false / null */
                    if (!strncmp(p, "true", 4)) { d = 1; e = (char *)p + 4; }
                    else if (!strncmp(p, "false", 5)) { d = 0; e = (char *)p + 5; }
                    else { d = 0; e = (char *)p + 4; }
                }
                p = e;
                if (!strcmp(key, "start")) w.start = d;
                else if (!strcmp(key, "end")) w.end = d;
                else if (!strcmp(key, "join")) w.join = d != 0;
            }
            free(key);
        }
        if (!w.text) w.text = xstrdup("");
        if (NW == CW) W = xrealloc(W, (CW = CW ? CW * 2 : 256) * sizeof(word));
        W[NW++] = w;
    }
}

static int is_break(const word *w) { return w->text[0] == '\n'; }
static int is_para(const word *w) { return w->text[0] == '\n' && w->text[1] == '\n'; }

/* ---------- writers ---------- */

static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

/* Plain text: words joined by spaces (no space before join words); tinypar breaks become newlines. */
static char *build_text(size_t from, size_t to, int keep_breaks) {
    size_t cap = 256, n = 0;
    char *s = xrealloc(NULL, cap);
    s[0] = 0;
    int at_line_start = 1;
    for (size_t i = from; i < to; i++) {
        const word *w = &W[i];
        const char *t = w->text;
        if (is_break(w)) {
            if (!keep_breaks) { continue; }
            /* trim trailing space */
            while (n > 0 && s[n - 1] == ' ') n--;
            t = is_para(w) ? "\n\n" : "\n";
            size_t l = strlen(t);
            if (n + l + 2 >= cap) s = xrealloc(s, cap = (cap + l) * 2);
            memcpy(s + n, t, l);
            n += l;
            s[n] = 0;
            at_line_start = 1;
            continue;
        }
        size_t l = strlen(t);
        if (n + l + 3 >= cap) s = xrealloc(s, cap = (cap + l) * 2);
        if (!at_line_start && !w->join && n > 0) s[n++] = ' ';
        memcpy(s + n, t, l);
        n += l;
        s[n] = 0;
        at_line_start = 0;
    }
    return s;
}

typedef struct {
    size_t from, to; /* word index range [from, to) */
    double start, end;
} cue;

static cue *C = NULL;
static size_t NC = 0;

static int ends_sentence(const char *t) {
    size_t l = strlen(t);
    while (l > 0 && (t[l - 1] == '"' || t[l - 1] == '\'' || t[l - 1] == ')')) l--;
    if (l == 0) return 0;
    char c = t[l - 1];
    if (c == '.' || c == '?' || c == '!' || c == ';' || c == ':') return 1;
    /* CJK full stops (UTF-8 E3 80 82, EF BC 9F, EF BC 81) */
    if (l >= 3 && ((unsigned char)t[l - 3] == 0xE3 && (unsigned char)t[l - 2] == 0x80 && (unsigned char)t[l - 1] == 0x82)) return 1;
    return 0;
}

/* Subtitle cues: cut at a tinypar break, a silence gap > 1.0 s, a sentence end once a cue has >= 20 chars, or when a
 * cue would exceed 84 chars / 7 s. Same rules as local-studio-mcp's transcribe_media formatter. */
static void build_cues(void) {
    const double MAX_DUR = 7.0, GAP = 1.0;
    const size_t MAX_CHARS = 84, SOFT_CHARS = 20;
    size_t i = 0;
    while (i < NW) {
        while (i < NW && is_break(&W[i])) i++;
        if (i >= NW) break;
        size_t from = i, chars = 0;
        double start = W[i].start;
        while (i < NW) {
            const word *w = &W[i];
            if (is_break(w)) break;
            size_t l = strlen(w->text) + (i > from && !w->join ? 1 : 0);
            if (i > from) {
                if (w->start - W[i - 1].end > GAP) break;
                if (chars + l > MAX_CHARS || w->end - start > MAX_DUR) break;
            }
            chars += l;
            i++;
            if (ends_sentence(w->text) && chars >= SOFT_CHARS) break;
        }
        C = xrealloc(C, (NC + 1) * sizeof(cue));
        C[NC].from = from;
        C[NC].to = i;
        C[NC].start = W[from].start;
        C[NC].end = W[i - 1].end > W[from].start ? W[i - 1].end : W[from].start + 0.5;
        NC++;
    }
}

static void fmt_ts(char *buf, double t, char sep) {
    if (t < 0) t = 0;
    long ms = (long)(t * 1000.0 + 0.5);
    snprintf(buf, 32, "%02ld:%02ld:%02ld%c%03ld", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, sep, ms % 1000);
}

static FILE *open_out(const char *prefix, const char *ext, char **path) {
    size_t l = strlen(prefix) + strlen(ext) + 1;
    *path = xrealloc(NULL, l);
    snprintf(*path, l, "%s%s", prefix, ext);
    FILE *f = fopen(*path, "w");
    if (!f) die("cannot write %s", *path);
    return f;
}

static void write_subs(const char *prefix, int vtt, char **path) {
    FILE *f = open_out(prefix, vtt ? ".vtt" : ".srt", path);
    if (vtt) fputs("WEBVTT\n\n", f);
    for (size_t c = 0; c < NC; c++) {
        char a[32], b[32];
        fmt_ts(a, C[c].start, vtt ? '.' : ',');
        fmt_ts(b, C[c].end, vtt ? '.' : ',');
        char *t = build_text(C[c].from, C[c].to, 0);
        if (vtt) fprintf(f, "%s --> %s\n%s\n\n", a, b, t);
        else fprintf(f, "%zu\n%s --> %s\n%s\n\n", c + 1, a, b, t);
        free(t);
    }
    fclose(f);
}

/* ---------- model discovery ---------- */

static char **list_models(const char *dir, size_t *count) {
    DIR *d = opendir(dir);
    char **v = NULL;
    *count = 0;
    if (!d) return NULL;
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l > 4 && !strcmp(e->d_name + l - 4, ".tzf")) {
            v = xrealloc(v, (*count + 1) * sizeof(char *));
            size_t pl = strlen(dir) + l + 2;
            v[*count] = xrealloc(NULL, pl);
            snprintf(v[*count], pl, "%s/%s", dir, e->d_name);
            (*count)++;
        }
    }
    closedir(d);
    /* deterministic order */
    for (size_t i = 0; i < *count; i++)
        for (size_t j = i + 1; j < *count; j++)
            if (strcmp(v[i], v[j]) > 0) { char *t = v[i]; v[i] = v[j]; v[j] = t; }
    return v;
}

/* Language codes from a model file name: "en-ru-uk.tzf" -> en, ru, uk (case-insensitive compare). */
static int name_has_lang(const char *path, const char *lang) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    char buf[256];
    snprintf(buf, sizeof buf, "%s", base);
    char *dot = strstr(buf, ".tzf");
    if (dot) *dot = 0;
    char base_lang[32];
    snprintf(base_lang, sizeof base_lang, "%s", lang);
    char *dash = strchr(base_lang, '-');
    if (dash) *dash = 0;
    for (char *tok = strtok(buf, "-"); tok; tok = strtok(NULL, "-"))
        if (!strcasecmp(tok, base_lang)) return 1;
    return 0;
}

/* ---------- main ---------- */

static void usage(void) {
    fprintf(stderr,
            "usage: tinyasr-cli -i AUDIO [-l LANG|auto] [-m MODELS_DIR] [-a MODEL.tzf] [-o OUT_PREFIX]\n"
            "                   [-t THREADS] [-b BEAM] [--no-para] [--no-files] [--json FILE] [--ffmpeg PATH]\n"
            "  -i  audio or video file (anything ffmpeg reads)\n"
            "  -l  language code (en, ru, es, ...) or auto (default: auto, via tinylid)\n"
            "  -m  directory with uncompressed *.tzf, silero_vad.onnx, tinylid.bin, tinypar.tpar\n"
            "      (default: $TINYASR_MODELS_DIR, else <cli dir>/../models-raw)\n"
            "  -a  recognizer model to use (default: first *.tzf in -m whose name lists the language)\n"
            "  -o  output prefix: writes PREFIX.txt .words.json .srt .vtt (.md with tinypar)\n"
            "      (default: input path without extension)\n"
            "  -t  threads (default 1)    -b  beam width (0 = library default 4, 1 = greedy)\n"
            "  --no-para   do not load tinypar (no paragraph breaks)\n"
            "  --no-files  only print the JSON summary (with words) to stdout\n"
            "  --json F    write the JSON summary to F instead of stdout\n");
}

int main(int argc, char **argv) {
    const char *in = NULL, *lang_arg = "auto", *models_dir = getenv("TINYASR_MODELS_DIR"), *asr_path = NULL;
    const char *prefix_arg = NULL, *json_path = NULL, *ffmpeg = "ffmpeg";
    unsigned threads = 1, beam = 0;
    int no_para = 0, no_files = 0;
    static struct option lo[] = {{"no-para", no_argument, 0, 'P'}, {"no-files", no_argument, 0, 'N'},
                                 {"json", required_argument, 0, 'J'}, {"ffmpeg", required_argument, 0, 'F'},
                                 {"help", no_argument, 0, 'h'}, {0, 0, 0, 0}};
    int c;
    while ((c = getopt_long(argc, argv, "i:l:m:a:o:t:b:h", lo, NULL)) != -1) {
        switch (c) {
        case 'i': in = optarg; break;
        case 'l': lang_arg = optarg; break;
        case 'm': models_dir = optarg; break;
        case 'a': asr_path = optarg; break;
        case 'o': prefix_arg = optarg; break;
        case 't': threads = (unsigned)atoi(optarg); break;
        case 'b': beam = (unsigned)atoi(optarg); break;
        case 'P': no_para = 1; break;
        case 'N': no_files = 1; break;
        case 'J': json_path = optarg; break;
        case 'F': ffmpeg = optarg; break;
        case 'h': usage(); return 0;
        default: usage(); return 2;
        }
    }
    if (!in) { usage(); return 2; }
    if (!file_exists(in)) die("input not found: %s", in);
    if (threads < 1) threads = 1;

    char exe_models[4096];
    if (!models_dir) {
        char self[4096];
        ssize_t l = readlink("/proc/self/exe", self, sizeof self - 1);
        if (l > 0) {
            self[l] = 0;
            char *s = strrchr(self, '/');
            if (s) *s = 0;
            snprintf(exe_models, sizeof exe_models, "%s/../models-raw", self);
            models_dir = exe_models;
        } else models_dir = "models-raw";
    }
    char vad_path[4096], lid_path[4096], par_path[4096];
    snprintf(vad_path, sizeof vad_path, "%s/silero_vad.onnx", models_dir);
    snprintf(lid_path, sizeof lid_path, "%s/tinylid.bin", models_dir);
    snprintf(par_path, sizeof par_path, "%s/tinypar.tpar", models_dir);
    if (!file_exists(vad_path)) die("missing %s (gunzip models/silero_vad.onnx.gz into the models dir)", vad_path);

    size_t nmodels = 0;
    char **models = NULL;
    if (asr_path) {
        if (!file_exists(asr_path)) die("model not found: %s", asr_path);
        models = xrealloc(NULL, sizeof(char *));
        models[0] = xstrdup(asr_path);
        nmodels = 1;
    } else {
        models = list_models(models_dir, &nmodels);
        if (nmodels == 0) die("no *.tzf model in %s", models_dir);
    }

    /* 1. decode audio */
    double t0 = now_ms();
    size_t n = 0;
    float *pcm = decode_audio(ffmpeg, in, &n);
    double t_audio = now_ms() - t0;
    double duration = (double)n / SR;

    /* 2. language */
    char lang[32];
    float lang_p = -1;
    double t_lid = 0;
    int auto_lang = !strcasecmp(lang_arg, "auto") || !*lang_arg;
    if (auto_lang) {
        /* candidates: language codes in the model file names */
        char cand[1024] = "";
        for (size_t i = 0; i < nmodels; i++) {
            const char *base = strrchr(models[i], '/');
            base = base ? base + 1 : models[i];
            char buf[256];
            snprintf(buf, sizeof buf, "%s", base);
            char *dot = strstr(buf, ".tzf");
            if (dot) *dot = 0;
            for (char *tok = strtok(buf, "-"); tok; tok = strtok(NULL, "-")) {
                char pat[40];
                snprintf(pat, sizeof pat, ",%s,", tok);
                char wrapped[1100];
                snprintf(wrapped, sizeof wrapped, ",%s,", cand);
                if (strstr(wrapped, pat)) continue;
                if (strlen(cand) + strlen(tok) + 2 < sizeof cand) {
                    if (*cand) strcat(cand, ",");
                    strcat(cand, tok);
                }
            }
        }
        if (!file_exists(lid_path)) die("language auto needs %s (or pass -l CODE)", lid_path);
        double tl = now_ms();
        size_t llen = 0, vlen = 0;
        unsigned char *lb = read_file(lid_path, &llen), *vb = read_file(vad_path, &vlen);
        TinylidModel *lid = lb ? tinylid_load(lb, llen) : NULL;
        if (!lid) die("cannot load %s", lid_path);
        tinylid_set_vad(lid, vb, vlen);
        tinylid_set_threads(lid, threads);
        int r = tinylid_detect(lid, pcm, n, cand, lang, sizeof lang, &lang_p);
        if (r != 1) {
            fprintf(stderr, "tinyasr-cli: tinylid found no speech among [%s]; using en\n", cand);
            snprintf(lang, sizeof lang, "en");
            lang_p = 0;
        }
        tinylid_free(lid);
        free(lb);
        free(vb);
        t_lid = now_ms() - tl;
    } else {
        snprintf(lang, sizeof lang, "%s", lang_arg);
    }

    /* 3. pick and load the model */
    const char *model = NULL;
    for (size_t i = 0; i < nmodels && !model; i++)
        if (asr_path || name_has_lang(models[i], lang)) model = models[i];
    if (!model) die("no model in the models dir has language '%s'", lang);
    char err[512] = "";
    double tm = now_ms();
    tinyasr_models *m = tinyasr_load_file(model, vad_path, err, sizeof err);
    if (!m) die("model load failed: %s", err);
    tinyasr_set_threads(m, threads);
    int para = 0;
    if (!no_para && file_exists(par_path)) {
        para = tinyasr_set_para_file(m, par_path, err, sizeof err);
        if (!para) fprintf(stderr, "tinyasr-cli: tinypar not loaded: %s\n", err);
    }
    double t_load = now_ms() - tm;

    /* 4. transcribe */
    double td = now_ms();
    tinyasr_file *f = tinyasr_file_new(m, lang, beam, err, sizeof err);
    if (!f) die("%s", err);
    const char *j;
    const size_t CHUNK = SR; /* 1 s */
    for (size_t off = 0; off < n; off += CHUNK) {
        size_t k = n - off < CHUNK ? n - off : CHUNK;
        tinyasr_file_push(f, pcm + off, k);
        while ((j = tinyasr_file_next(f))) parse_words(j);
    }
    tinyasr_file_finish(f);
    while ((j = tinyasr_file_next(f))) parse_words(j);
    const char *used_lang = tinyasr_file_lang(f);
    char used[32];
    snprintf(used, sizeof used, "%s", used_lang ? used_lang : lang);
    tinyasr_file_free(f);
    double t_decode = now_ms() - td;
    double t_total = now_ms() - t0;

    build_cues();
    char *text = build_text(0, NW, 1);

    /* 5. outputs */
    char *p_txt = NULL, *p_json = NULL, *p_srt = NULL, *p_vtt = NULL, *p_md = NULL;
    if (!no_files) {
        char prefix[4096];
        if (prefix_arg) snprintf(prefix, sizeof prefix, "%s", prefix_arg);
        else {
            snprintf(prefix, sizeof prefix, "%s", in);
            char *dot = strrchr(prefix, '.'), *sl = strrchr(prefix, '/');
            if (dot && (!sl || dot > sl)) *dot = 0;
        }
        FILE *o = open_out(prefix, ".txt", &p_txt);
        fprintf(o, "%s\n", text);
        fclose(o);
        o = open_out(prefix, ".words.json", &p_json);
        fputs("[\n", o);
        for (size_t i = 0; i < NW; i++) {
            fputs("  {\"text\": ", o);
            json_str(o, W[i].text);
            fprintf(o, ", \"start\": %.2f, \"end\": %.2f%s}%s\n", W[i].start, W[i].end, W[i].join ? ", \"join\": true" : "",
                    i + 1 < NW ? "," : "");
        }
        fputs("]\n", o);
        fclose(o);
        write_subs(prefix, 0, &p_srt);
        write_subs(prefix, 1, &p_vtt);
        if (para) {
            o = open_out(prefix, ".md", &p_md);
            fprintf(o, "%s\n", text);
            fclose(o);
        }
    }

    /* 6. JSON summary */
    FILE *js = stdout;
    if (json_path) {
        js = fopen(json_path, "w");
        if (!js) die("cannot write %s", json_path);
    }
    fprintf(js, "{\n  \"ok\": true,\n  \"input\": ");
    json_str(js, in);
    fprintf(js, ",\n  \"model\": ");
    json_str(js, model);
    fprintf(js, ",\n  \"language\": ");
    json_str(js, used);
    fprintf(js, ",\n  \"language_auto\": %s,\n  \"language_probability\": %.4f,\n", auto_lang ? "true" : "false",
            lang_p < 0 ? 1.0 : lang_p);
    fprintf(js, "  \"paragraphs\": %s,\n  \"threads\": %u,\n  \"beam\": %u,\n  \"audio_seconds\": %.3f,\n",
            para ? "true" : "false", threads, beam, duration);
    fprintf(js, "  \"timing_ms\": {\"audio_decode\": %.1f, \"lid\": %.1f, \"model_load\": %.1f, \"transcribe\": %.1f, "
                "\"total\": %.1f},\n",
            t_audio, t_lid, t_load, t_decode, t_total);
    size_t n_spoken = 0; /* words without tinypar's "\n" / "\n\n" break tokens */
    for (size_t i = 0; i < NW; i++) n_spoken += !is_break(&W[i]);
    fprintf(js, "  \"rtf_transcribe\": %.5f,\n  \"word_count\": %zu,\n  \"cue_count\": %zu,\n  \"text\": ", t_decode / 1e3 / duration,
            n_spoken, NC);
    json_str(js, text);
    fprintf(js, ",\n  \"outputs\": {");
    const char *names[] = {"txt", "words_json", "srt", "vtt", "md"};
    char *paths[] = {p_txt, p_json, p_srt, p_vtt, p_md};
    int first = 1;
    for (int i = 0; i < 5; i++)
        if (paths[i]) {
            fprintf(js, "%s\"%s\": ", first ? "" : ", ", names[i]);
            json_str(js, paths[i]);
            first = 0;
        }
    fprintf(js, "},\n  \"words\": [");
    for (size_t i = 0; i < NW; i++) {
        fprintf(js, "%s{\"text\": ", i ? ", " : "");
        json_str(js, W[i].text);
        fprintf(js, ", \"start\": %.2f, \"end\": %.2f%s}", W[i].start, W[i].end, W[i].join ? ", \"join\": true" : "");
    }
    fprintf(js, "]\n}\n");
    if (js != stdout) fclose(js);

    free(text);
    tinyasr_free(m);
    free(pcm);
    return 0;
}
