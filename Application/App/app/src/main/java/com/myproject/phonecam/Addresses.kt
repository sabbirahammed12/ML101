package com.myproject.phonecam

import java.net.Inet4Address
import java.net.NetworkInterface

/** The phone's addresses that a PC can reach (Wi-Fi, hotspot, USB tethering), each with a friendly name. */
object Addresses {

    data class Entry(val label: String, val ip: String)

    // mobile data, VPN and other internal interfaces: a PC cannot reach the phone through them
    private val SKIP = listOf("lo", "rmnet", "ccmni", "v4-", "clat", "dummy", "tun", "p2p", "ip6tnl", "sit", "ifb", "bond")

    fun list(): List<Entry> {
        val found = ArrayList<Entry>()
        val interfaces = try {
            NetworkInterface.getNetworkInterfaces()?.toList() ?: emptyList()
        } catch (e: Exception) {
            emptyList()
        }
        for (ni in interfaces) {
            val name = ni.name ?: continue
            val usable = try {
                ni.isUp && !ni.isLoopback
            } catch (e: Exception) {
                false
            }
            if (!usable || SKIP.any { name.startsWith(it) }) continue
            for (address in ni.inetAddresses.toList()) {
                if (address !is Inet4Address || address.isLoopbackAddress || address.isLinkLocalAddress) continue
                val ip = address.hostAddress ?: continue
                found.add(Entry(labelFor(name), ip))
            }
        }
        return found.distinctBy { it.ip }.sortedBy { order(it.label) }
    }

    private fun labelFor(name: String): String = when {
        name.startsWith("wlan") -> "Wi-Fi"
        name.startsWith("swlan") || name.startsWith("ap") || name.startsWith("softap") -> "Hotspot"
        name.startsWith("rndis") || name.startsWith("usb") || name.startsWith("ncm") -> "USB tethering"
        name.startsWith("eth") -> "Ethernet"
        else -> name
    }

    private fun order(label: String): Int = when (label) {
        "Wi-Fi" -> 0
        "Hotspot" -> 1
        "USB tethering" -> 2
        else -> 3
    }
}
