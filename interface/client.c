// Native Linux client for Gaussian External and ORCA ExtOpt. Local FP64 wire format.
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "AdaQC binary protocol requires a little-endian client"
#endif
_Static_assert(sizeof(double) == 8 && sizeof(int) == 4, "Unexpected native types");
enum { MAX_ATOMS = 4096, LINE = 4096 };
static const char *message_file;

static _Noreturn void fail(const char *msg) {
    fprintf(stderr, "AdaQC: %s\n", msg);
    if (message_file) {
        FILE *m = fopen(message_file, "a");
        if (m) { fprintf(m, "AdaQC: %s\n", msg); fclose(m); }
    }
    exit(EXIT_FAILURE);
}

static FILE *open_file(const char *path, const char *mode) {
    FILE *fp = fopen(path, mode);
    if (!fp) { perror(path); fail("Cannot open job file"); }
    return fp;
}

static void finish(FILE *fp) {
    if (ferror(fp) || fclose(fp)) fail("Job file I/O error");
}

static char *field(FILE *fp, char s[LINE]) {
    if (!fgets(s, LINE, fp)) return NULL;
    if (!strchr(s, '\n') && !feof(fp)) fail("Input line too long");
    s[strcspn(s, "#\r\n")] = 0;
    while (isspace((unsigned char)*s)) ++s;
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n-1])) s[--n] = 0;
    return s;
}

static int number(const char *s) {
    if (!s || !*s) fail("Missing integer field");
    char *end;
    long v = strtol(s, &end, 10);
    if (*end || v < -1000000 || v > 1000000) fail("Invalid integer field or unsupported point charges");
    return (int)v;
}

static unsigned char atomic_number(const char *sym) {
    static const char *const symbols[] = {
        "", "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
        "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr",
        "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe",
        "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
        "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn","Fr","Ra","Ac",
        "Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf","Db","Sg",
        "Bh","Hs","Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og"
    };
    if (isdigit((unsigned char)*sym)) {
        int z = number(sym);
        if (z >= 1 && z <= 118) return (unsigned char)z;
    }
    for (int i=1; i<=118; ++i)
        if (!strcasecmp(sym, symbols[i])) return (unsigned char)i;
    fail("Invalid element or unsupported ghost atom");
}

static void transfer(int fd, void *buf, size_t count, int sending) {
    char *pos = buf;
    while (count) {
        ssize_t n = sending ? send(fd, pos, count, MSG_NOSIGNAL) : recv(fd, pos, count, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) fail("Server disconnected during calculation");
        pos += n;
        count -= (size_t)n;
    }
}

static double *query(int orca, int n, int order, int q, int mult, unsigned char *z, double *xyz) {
    const char *name = getenv("ADAQC_INSTANCE");
    if (!name) name = "default";
    if (!*name || strlen(name) > 40) fail("Invalid ADAQC_INSTANCE");
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    int len = snprintf(addr.sun_path+1, sizeof(addr.sun_path)-1, "adaqc-%u-%s", getuid(), name);
    if (len <= 0 || (size_t)len >= sizeof(addr.sun_path)-1) fail("Invalid socket name");
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || connect(fd, (struct sockaddr *)&addr,
                         offsetof(struct sockaddr_un, sun_path)+1+(size_t)len))
        fail("Server unavailable. Run python AdaQC_server.py and wait for warm-up.");
    struct ucred peer;
    socklen_t size = sizeof(peer);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &size) || peer.uid != getuid())
        fail("Unexpected server owner");
    int request[5] = {0,n,order,q,mult};
    memcpy(request, orca ? "AQA1" : "AQB1", 4);
    transfer(fd, request, sizeof(request), 1);
    transfer(fd, z, n, 1);
    transfer(fd, xyz, 3*n*sizeof(double), 1);
    uint32_t reply[3];
    transfer(fd, reply, sizeof(reply), 0);
    if (memcmp(reply, "AQR1", 4)) fail("Wrong response protocol");
    if (reply[1]) {
        char error[4097] = {0};
        if (reply[2] > 4096) fail("Invalid error frame");
        transfer(fd, error, reply[2], 0);
        fail(error);
    }
    size_t d = 3u*n;
    size_t count = 1 + (order ? d : 0) + (order==2 ? d*(d+1)/2 : 0);
    if (reply[2] != count) fail("Server result has wrong dimensions");
    double *data = malloc(count*sizeof(double));
    if (!data) fail("Cannot allocate response");
    transfer(fd, data, count*sizeof(double), 0);
    close(fd);
    for (size_t i=0; i<count; i++) if (!isfinite(data[i])) fail("Non-finite result");
    return data;
}

static void triples(FILE *fp, const double *x, int n) {
    for (int i=0; i<n; i+=3)
        fprintf(fp, "%20.12E%20.12E%20.12E\n", x[i], x[i+1], x[i+2]);
}

static void gaussian_output(const char *path, int d, int order, const double *data) {
    FILE *fp = open_file(path, "w");
    fprintf(fp, "%20.12E%20.12E%20.12E%20.12E\n", data[0], 0., 0., 0.);
    if (order) triples(fp, data+1, d);
    if (order == 2) {
        // Polarizability and dipole derivatives are required records, not predicted here.
        const double zeros[3] = {0};
        for (int i=0; i<2+d; ++i) triples(fp, zeros, 3);
        triples(fp, data+1+d, d*(d+1)/2);
    }
    finish(fp);
}

static void orca_output(const char *xyz, int d, int order, const double *data) {
    char path[LINE+12];
    const char *slash = strrchr(xyz, '/');
    strcpy(path, slash ? slash+1 : xyz);
    char *suffix = strrchr(path, '.');
    if (!suffix) suffix = path+strlen(path);
    strcpy(suffix, ".engrad");
    FILE *fp = open_file(path, "w");
    fprintf(fp, "#\n# Number of atoms\n#\n%d\n#\n# Total energy [Eh]\n#\n%.16e\n", d/3, data[0]);
    if (order) {
        fprintf(fp, "#\n# Gradient [Eh/Bohr]\n#\n");
        for (int i=0; i<d; i++) fprintf(fp, " %.16e\n", data[1+i]);
    }
    finish(fp);
    if (order != 2) return;
    strcpy(suffix, ".hess");
    fp = open_file(path, "w");
    fprintf(fp, "$orca_hessian_file\n\n$hessian\n%d\n", d);
    const double *h = data+1+d;
    for (int col=0; col<d; col+=5) {
        fprintf(fp, "%6s", "");
        for (int j=col; j<col+5 && j<d; ++j) fprintf(fp, " %22d", j);
        fputc('\n',fp);
        for (int i=0; i<d; i++) {
            fprintf(fp, "%6d", i);
            for (int j=col; j<col+5 && j<d; ++j) {
                int r = i>j ? i : j, c = i>j ? j : i;
                fprintf(fp, " %22.15e", h[r*(r+1)/2+c]);
            }
            fputc('\n', fp);
        }
    }
    fputs("\n$end\n", fp);
    finish(fp);
}

int main(int argc, char **argv) {
    const int orca = argc==2;
    if (!orca && argc!=4 && argc!=7)
        fail("Usage: gau_adaqc_wrapper layer in out [msg fchk matel] or orca_adaqc_wrapper input");
    if (argc==7) message_file = argv[4];
    char line[LINE], xyz_path[LINE];
    int n, order, q, mult;
    FILE *fp = open_file(argv[orca ? 1 : 2], "r");
    if (orca) {
        char *s = field(fp, line);
        if (!s || !*s) fail("Missing XYZ path");
        strcpy(xyz_path, s);
        q = number(field(fp,line));
        mult = number(field(fp,line));
        number(field(fp,line));  // host core count, separate from the server
        int g = number(field(fp,line)), h = 0;
        // ORCA 7 inserts an empty point-charge filename before the Hessian flag.
        s = field(fp,line);
        if (s && !*s) s = field(fp,line);
        if (s && *s) h = number(s);
        if ((g!=0 && g!=1) || (h!=0 && h!=1)) fail("Invalid ORCA derivative flags");
        while ((s=field(fp,line))) if (*s) fail("External point charges are unsupported");
        order = h ? 2 : g;
        finish(fp);
        fp = open_file(xyz_path, "r");
        n = number(field(fp,line));
        if (!field(fp,line)) fail("Short XYZ header");
    } else {
        if (!fgets(line, LINE, fp) || sscanf(line,"%d%d%d%d",&n,&order,&q,&mult)!=4)
            fail("Invalid Gaussian External input");
    }
    if (n<1 || n>MAX_ATOMS || mult<1 || order<0 || order>2) fail("Invalid atom count, multiplicity or derivative order");
    unsigned char z[MAX_ATOMS];
    double xyz[3*MAX_ATOMS];
    for (int i=0; i<n; i++) {
        char sym[16];
        double *r = xyz+3*i;
        if (!fgets(line, LINE, fp)) fail("Missing atom");
        for (char *s=line; *s; s++) if ((*s=='D' || *s=='d') && s>line && isdigit((unsigned char)s[-1])) *s='E';
        if (sscanf(line, "%15s%lf%lf%lf", sym,r,r+1,r+2)!=4) fail("Invalid Cartesian coordinates");
        z[i] = atomic_number(sym);
    }
    finish(fp);
    double *data = query(orca,n,order,q,mult,z,xyz);
    if (orca) orca_output(xyz_path, 3*n, order, data);
    else gaussian_output(argv[3], 3*n, order, data);
    printf("SCF Done:  E(AdaQC) =  %.15g     A.U.\n",data[0]);
    free(data);
    return 0;
}
