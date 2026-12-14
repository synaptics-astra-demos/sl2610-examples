# Edit the rotation of ONE output in a weston.ini; every other section, including the
# [output] sections of other displays (e.g. DPI-1), is copied through unchanged.
#
#   awk -v action=portrait  -v output=DSI-1 -f weston_output.awk weston.ini > new.ini
#   awk -v action=landscape -v output=DSI-1 -f weston_output.awk weston.ini > new.ini
#
# portrait : set transform=rotate-270 in the [output] section named `output`, adding the
#            section (mode=800x480@60.0) if there is none.
# landscape: remove that whole [output] section, which is what portrait added, so the file
#            goes back to the image's default (no section for this output).
#
# Plain POSIX awk (also runs on the board's BusyBox awk).

# Blank lines are held back until a line follows them, so removing the last section also
# removes the blank line that separated it from the one before.
function emit(line) {
    if (line ~ /^[ \t\r]*$/) { pending[npending++] = line; return }
    for (j = 0; j < npending; j++) print pending[j]
    npending = 0
    last_dropped = 0
    print line
}

function flush(    i, name, managed, kept, last, k) {
    if (n == 0) return
    name = ""
    if (lines[0] ~ /^[ \t]*\[output\][ \t\r]*$/) {
        for (i = 1; i < n; i++) {
            if (lines[i] ~ /^[ \t]*name[ \t]*=/) {
                name = lines[i]
                sub(/^[^=]*=[ \t]*/, "", name)
                sub(/[ \t\r]*$/, "", name)
            }
        }
    }
    managed = (name == output)
    if (!managed) {
        for (i = 0; i < n; i++) emit(lines[i])
        n = 0
        return
    }

    found = 1
    if (action == "landscape") { n = 0; last_dropped = 1; return }   # drop the section
    kept = 0
    for (i = 0; i < n; i++) {
        if (lines[i] ~ /^[ \t]*transform[ \t]*=/) continue   # drop the active transform (a commented one stays)
        keep[kept++] = lines[i]
    }
    last = kept - 1
    while (last > 0 && keep[last] ~ /^[ \t\r]*$/) last--     # insert before the section's trailing blank lines
    for (k = 0; k < kept; k++) {
        emit(keep[k])
        if (k == last && action == "portrait") emit("transform=rotate-270")
    }
    n = 0
}

/^[ \t]*\[/ { flush() }                  # a new section begins
{ lines[n++] = $0 }

END {
    flush()
    if (action == "portrait" && !found) {
        if (npending == 0) emit("")        # separate the new section from the one before
        emit("[output]")
        emit("name=" output)
        emit("mode=800x480@60.0")
        emit("transform=rotate-270")
    }
    if (action == "landscape" && last_dropped) npending = 0   # the dropped section was last
    for (j = 0; j < npending; j++) print pending[j]
}
