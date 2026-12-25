# Looks at a computer and changes nothing:  ssh SECOND sh -s < look.sh
# The last line is "OK", or "STOP" with the reason.
stop=
threads=$(nproc)
load=$(cut -d' ' -f1 /proc/loadavg)
memory=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
disk=$(df -Pk /tmp | awk 'NR == 2 {printf "%d", $4 / 1048576}')
echo "$(uname -sm), $threads processor threads, load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "memory available: $memory GB; free in /tmp: $disk GB"
awk "BEGIN {exit !($load > $threads / 2)}" && stop="$stop; busy"
[ "$memory" -lt 16 ] && stop="$stop; little memory"
[ "$disk" -lt 20 ] && stop="$stop; little disk space"
if [ -x "$HOME/.local/bin/uv" ]; then
    echo "$("$HOME/.local/bin/uv" --version) in .local/bin"
else
    stop="$stop; no uv in .local/bin"
fi
command -v taskset >/dev/null || stop="$stop; no taskset"
ss -ltn | grep -qE ':1870[12] ' && stop="$stop; port 18701 or 18702 is in use"
if [ -n "$stop" ]; then echo "STOP$stop"; else echo "OK"; fi
