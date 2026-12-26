/* The host side of a guest connection may go away while the guest is slow to take what has come: libslirp's
   buffer is then full, it asks to write only, and poll reports the hang-up all the same. libslirp reads on a
   hang-up and stops the program (an assertion in soread) when the buffer has no room (get_revents).

   A guest made of raw frames connects to a server on this machine, never acknowledges the data, and sends
   some after the server has reset the connection. */
#include "../host/net_slirp.c"

#include <signal.h>
#include <sys/socket.h>

void hv_machine_wake(HvMachine *m) { (void)m; }
int hv_dns_proxy_take(const uint8_t *f, uint32_t n, void (*send)(const uint8_t *, uint32_t, int)) {
    (void)f, (void)n, (void)send;
    return 0;
}
void hv_dns_proxy_start(void) {}
void hv_dns_proxy_stop(void) {}

static const uint8_t guest_mac[6] = {2, 0, 0, 0, 0, 1}, guest_ip[4] = {10, 0, 2, 15}, host_ip[4] = {10, 0, 2, 2};
static uint32_t their_seq; /* of the last SYN-ACK */
static uint16_t synack_port;

static void put16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 8), p[1] = (uint8_t)v; }
static void put32(uint8_t *p, uint32_t v) { put16(p, v >> 16), put16(p + 2, v); }
static uint32_t get32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

static uint32_t sum(const uint8_t *p, uint32_t n, uint32_t s) {
    for (uint32_t i = 0; i < n; i++) s += i & 1 ? p[i] : (uint32_t)p[i] << 8;
    while (s >> 16) s = (s & 0xffff) + (s >> 16);
    return s;
}

int hv_virtio_net_receive(HvVirtioNet *n, const uint8_t *f, uint32_t len) {
    (void)n;
    if (len >= 54 && f[12] == 8 && f[13] == 0 && f[23] == 6 && (f[47] & 0x12) == 0x12)
        synack_port = (uint16_t)(f[36] << 8 | f[37]), their_seq = get32(f + 38);
    return 1;
}

static void tcp(HvVirtioNet *n, uint16_t from, uint16_t to, uint32_t seq, uint32_t ack, uint8_t flags, uint32_t len) {
    uint8_t f[1500] = {0x52, 0x55, 10, 0, 2, 2};
    memcpy(f + 6, guest_mac, 6), f[12] = 8;
    uint8_t *ip = f + 14, *t = ip + 20;
    ip[0] = 0x45, put16(ip + 2, 40 + len), ip[8] = 64, ip[9] = 6;
    memcpy(ip + 12, guest_ip, 4), memcpy(ip + 16, host_ip, 4);
    put16(ip + 10, ~sum(ip, 20, 0));
    put16(t, from), put16(t + 2, to), put32(t + 4, seq), put32(t + 8, ack);
    t[12] = 5 << 4, t[13] = flags, put16(t + 14, 65535);
    put16(t + 16, ~sum(t, 20 + len, sum(ip + 12, 8, 6 + 20 + len)));
    n->transmit(n->opaque, f, 54 + len);
}

static int connect_guest(HvVirtioNet *n, uint16_t from, uint16_t to) {
    synack_port = 0;
    tcp(n, from, to, 1000, 0, 2, 0);
    for (int i = 0; i < 300 && synack_port != from; i++) usleep(10000), hv_net_poll();
    if (synack_port != from) return 0;
    tcp(n, from, to, 1001, their_seq + 1, 0x10, 0);
    return 1;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN); /* as hv_vm does */
    static HvVirtioNet nic;
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t al = sizeof a;
    if (srv < 0 || bind(srv, (struct sockaddr *)&a, sizeof a) || listen(srv, 4) || getsockname(srv, (struct sockaddr *)&a, &al))
        return perror("server"), 1;
    uint16_t port = ntohs(a.sin_port);
    if (hv_net_attach((HvMachine *)&nic, &nic)) return puts("no network"), 1;

    uint8_t arp[42] = {255, 255, 255, 255, 255, 255, 2, 0, 0, 0, 0, 1, 8, 6, 0, 1, 8, 0, 6, 4, 0, 1};
    memcpy(arp + 22, guest_mac, 6), memcpy(arp + 28, guest_ip, 4), memcpy(arp + 38, host_ip, 4);
    nic.transmit(nic.opaque, arp, sizeof arp);

    for (int round = 0; round < 4; round++) {
        uint16_t from = (uint16_t)(40000 + round);
        if (!connect_guest(&nic, from, port)) return printf("round %d: no connection\n", round), 1;
        int c = accept(srv, NULL, NULL);
        fcntl(c, F_SETFL, O_NONBLOCK);
        static uint8_t data[16384];
        size_t sent = 0;
        for (int idle = 0; idle < 20;) { /* until libslirp's buffer and the kernel's are full */
            ssize_t r = send(c, data, sizeof data, 0);
            if (r > 0) sent += (size_t)r, idle = 0;
            else usleep(10000), idle++;
            hv_net_poll();
        }
        if (sent < 200000) return printf("round %d: only %zu bytes went out\n", round, sent), 1;
        struct linger now = {1, 0};
        setsockopt(c, SOL_SOCKET, SO_LINGER, &now, sizeof now);
        close(c); /* a reset, with data still unread on libslirp's side */
        usleep(50000);
        tcp(&nic, from, port, 1001, their_seq + 1, 0x18, 100); /* cannot be sent on: libslirp asks to write */
        for (int i = 0; i < 20; i++) usleep(10000), hv_net_poll();
    }
    if (!connect_guest(&nic, 41000, port)) return puts("the network is dead"), 1;
    hv_net_detach();
    close(srv);
    puts("a host connection reset while the guest's buffer is full: ok");
    return 0;
}
