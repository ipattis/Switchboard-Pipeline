#!/bin/zsh
# Stop only the demo in this project, never the user's regular oMLX server.
cd "${0:A:h}" || exit 1
pid=$(/usr/sbin/lsof -t -nP -iTCP:18765 -sTCP:LISTEN)
if [[ -z "$pid" ]]; then
  print "Switchboard is already stopped."
  exit 0
fi
if [[ "$pid" != <-> ]] || ! /usr/sbin/lsof -a -p "$pid" -d cwd -Fn | /usr/bin/grep -Fqx "n$PWD" || ! /bin/ps -p "$pid" -o command= | /usr/bin/grep -Eq '(^|[ /])app\.py( |$)'; then
  print "Port 18765 belongs to another process. Left it running."
  exit 1
fi
# A submitted login-session job would be relaunched if we only killed its PID.
label=local.switchboard.wsp-demo.18765
managed_pid=$(/bin/launchctl list | /usr/bin/awk -v name="$label" '$3 == name {print $1}')
if [[ "$managed_pid" == "$pid" ]]; then
  /bin/launchctl remove "$label" || exit 1
  # launchctl can return before the server and its oMLX child have exited.
  for attempt in {1..100}; do
    if ! /bin/launchctl list "$label" >/dev/null 2>&1; then
      print "Switchboard stopped."
      exit 0
    fi
    /bin/sleep 0.25
  done
  print "Switchboard is still shutting down. See runtime/switchboard.log."
  exit 1
fi
exec /bin/kill -TERM "$pid"
