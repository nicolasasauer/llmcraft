//! Prüfung von IP-Adressen für den Seitenabruf.
//!
//! Gesperrt ist alles, was nicht ins öffentliche Internet gehört: Loopback,
//! private Netze, Link-Local, Cloud-Metadaten, CGNAT/Tailscale, Multicast,
//! unspezifizierte und reservierte Adressen. IPv6-Adressen, die eine
//! IPv4-Adresse einbetten (gemappt, kompatibel, NAT64, 6to4), werden nach der
//! eingebetteten Adresse beurteilt.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// Grund, warum `ip` gesperrt ist, oder `None`, wenn sie öffentlich ist.
pub fn blocked_reason(ip: IpAddr) -> Option<&'static str> {
    match ip {
        IpAddr::V4(v4) => blocked_v4(v4),
        IpAddr::V6(v6) => blocked_v6(v6),
    }
}

fn in_v4(ip: Ipv4Addr, net: [u8; 4], prefix: u32) -> bool {
    let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
    u32::from(ip) & mask == u32::from(Ipv4Addr::from(net)) & mask
}

fn in_v6(ip: Ipv6Addr, net: [u16; 8], prefix: u32) -> bool {
    let mask = if prefix == 0 { 0 } else { u128::MAX << (128 - prefix) };
    u128::from(ip) & mask == u128::from(Ipv6Addr::from(net)) & mask
}

fn blocked_v4(ip: Ipv4Addr) -> Option<&'static str> {
    // Die Metadaten zuerst, damit die Meldung den eigentlichen Grund nennt.
    if ip == Ipv4Addr::new(169, 254, 169, 254) {
        return Some("Cloud-Metadaten (169.254.169.254)");
    }
    let rules: &[([u8; 4], u32, &str)] = &[
        ([0, 0, 0, 0], 8, "unspezifiziert/„dieses Netz“ (0.0.0.0/8)"),
        ([127, 0, 0, 0], 8, "Loopback (127.0.0.0/8)"),
        ([10, 0, 0, 0], 8, "privates Netz (10.0.0.0/8)"),
        ([172, 16, 0, 0], 12, "privates Netz (172.16.0.0/12)"),
        ([192, 168, 0, 0], 16, "privates Netz (192.168.0.0/16)"),
        ([169, 254, 0, 0], 16, "Link-Local (169.254.0.0/16)"),
        ([100, 64, 0, 0], 10, "CGNAT/Tailscale (100.64.0.0/10)"),
        ([192, 0, 0, 0], 24, "IETF-Protokolladressen (192.0.0.0/24)"),
        ([192, 0, 2, 0], 24, "Dokumentation (192.0.2.0/24)"),
        ([198, 51, 100, 0], 24, "Dokumentation (198.51.100.0/24)"),
        ([203, 0, 113, 0], 24, "Dokumentation (203.0.113.0/24)"),
        ([198, 18, 0, 0], 15, "Messnetz (198.18.0.0/15)"),
        ([224, 0, 0, 0], 4, "Multicast (224.0.0.0/4)"),
        ([240, 0, 0, 0], 4, "reserviert/Broadcast (240.0.0.0/4)"),
    ];
    rules.iter().find(|(net, prefix, _)| in_v4(ip, *net, *prefix)).map(|(_, _, why)| *why)
}

fn blocked_v6(ip: Ipv6Addr) -> Option<&'static str> {
    if ip.is_unspecified() {
        return Some("unspezifiziert (::)");
    }
    if ip.is_loopback() {
        return Some("Loopback (::1)");
    }
    // AWS bietet die Metadaten auch über IPv6 an (liegt zudem im ULA-Bereich).
    if ip == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254) {
        return Some("Cloud-Metadaten (fd00:ec2::254)");
    }
    // Eingebettete IPv4-Adressen nach der IPv4-Regel beurteilen.
    if let Some(v4) = ip.to_ipv4_mapped() {
        return blocked_v4(v4).map(|_| "IPv4-gemappte Adresse eines gesperrten Bereichs (::ffff:0:0/96)");
    }
    let o = ip.octets();
    let tail_v4 = Ipv4Addr::new(o[12], o[13], o[14], o[15]);
    if in_v6(ip, [0, 0, 0, 0, 0, 0, 0, 0], 96) {
        // IPv4-kompatibel (veraltet): nie ein legitimes Ziel.
        return Some("IPv4-kompatible Adresse (::/96, veraltet)");
    }
    if in_v6(ip, [0x64, 0xff9b, 0, 0, 0, 0, 0, 0], 96) && blocked_v4(tail_v4).is_some() {
        return Some("NAT64-Adresse eines gesperrten IPv4-Bereichs (64:ff9b::/96)");
    }
    if in_v6(ip, [0x2002, 0, 0, 0, 0, 0, 0, 0], 16) {
        let embedded = Ipv4Addr::new(o[2], o[3], o[4], o[5]);
        if blocked_v4(embedded).is_some() {
            return Some("6to4-Adresse eines gesperrten IPv4-Bereichs (2002::/16)");
        }
    }
    let rules: &[([u16; 8], u32, &str)] = &[
        ([0xfc00, 0, 0, 0, 0, 0, 0, 0], 7, "Unique Local Address (fc00::/7)"),
        ([0xfe80, 0, 0, 0, 0, 0, 0, 0], 10, "Link-Local (fe80::/10)"),
        ([0xfec0, 0, 0, 0, 0, 0, 0, 0], 10, "Site-Local (fec0::/10, veraltet)"),
        ([0xff00, 0, 0, 0, 0, 0, 0, 0], 8, "Multicast (ff00::/8)"),
        ([0x0100, 0, 0, 0, 0, 0, 0, 0], 64, "Verwerfen (100::/64)"),
        ([0x2001, 0x0db8, 0, 0, 0, 0, 0, 0], 32, "Dokumentation (2001:db8::/32)"),
        ([0x64, 0xff9b, 1, 0, 0, 0, 0, 0], 48, "lokales NAT64 (64:ff9b:1::/48)"),
    ];
    rules.iter().find(|(net, prefix, _)| in_v6(ip, *net, *prefix)).map(|(_, _, why)| *why)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocked(s: &str) -> bool {
        blocked_reason(s.parse().unwrap()).is_some()
    }

    #[test]
    fn blocks_all_ipv4_ranges() {
        for s in [
            "0.0.0.0",
            "0.1.2.3",
            "127.0.0.1",
            "127.255.255.254",
            "10.0.0.1",
            "10.255.255.255",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.0.1",
            "192.168.255.255",
            "169.254.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.100.100.200", // Alibaba-Metadaten, liegt im CGNAT-Bereich
            "100.127.255.255",
            "224.0.0.1",
            "239.255.255.250",
            "255.255.255.255",
            "240.0.0.1",
            "192.0.0.170",
            "192.0.2.1",
            "198.18.0.1",
        ] {
            assert!(blocked(s), "{s} müsste gesperrt sein");
        }
    }

    #[test]
    fn range_edges_stay_public() {
        for s in ["172.15.255.255", "172.32.0.0", "100.63.255.255", "100.128.0.0", "11.0.0.0", "1.1.1.1", "8.8.8.8", "93.184.216.34", "223.255.255.255", "169.253.255.255", "192.169.0.0"] {
            assert!(!blocked(s), "{s} müsste erlaubt sein");
        }
    }

    #[test]
    fn metadata_has_its_own_reason() {
        assert!(blocked_reason("169.254.169.254".parse().unwrap()).unwrap().contains("Metadaten"));
        assert!(blocked_reason("fd00:ec2::254".parse().unwrap()).unwrap().contains("Metadaten"));
        assert!(blocked_reason("100.64.0.1".parse().unwrap()).unwrap().contains("Tailscale"));
    }

    #[test]
    fn blocks_all_ipv6_ranges() {
        for s in ["::", "::1", "fc00::1", "fd12:3456::1", "fd00:ec2::254", "fe80::1", "febf::1", "fec0::1", "ff02::1", "ff05::2", "100::1", "2001:db8::1", "64:ff9b:1::1"] {
            assert!(blocked(s), "{s} müsste gesperrt sein");
        }
    }

    #[test]
    fn blocks_mapped_and_embedded_ipv4() {
        for s in [
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::ffff:192.168.1.1",
            "::ffff:169.254.169.254",
            "::ffff:100.64.0.1",
            "::ffff:0.0.0.0",
            "::ffff:224.0.0.1",
            "::127.0.0.1",
            "::8.8.8.8",
            "64:ff9b::127.0.0.1",
            "64:ff9b::a9fe:a9fe",
            "2002:7f00:1::",
            "2002:c0a8:101::1",
        ] {
            assert!(blocked(s), "{s} müsste gesperrt sein");
        }
        assert!(blocked_reason("::ffff:127.0.0.1".parse().unwrap()).unwrap().contains("gemappt"));
    }

    #[test]
    fn public_ipv6_and_mapped_public_ipv4_are_allowed() {
        for s in ["2606:4700:4700::1111", "2001:4860:4860::8888", "::ffff:8.8.8.8", "64:ff9b::808:808", "2002:808:808::1"] {
            assert!(!blocked(s), "{s} müsste erlaubt sein");
        }
    }
}
