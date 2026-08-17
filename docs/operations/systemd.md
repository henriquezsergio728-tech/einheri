# Systemd User Service

Einheri supports a user-service deployment model. The unit runs the installed `ein serve`
command and does not reference a source checkout.

Print the unit:

```bash
ein service unit > ~/.config/systemd/user/einheri.service
systemctl --user daemon-reload
systemctl --user enable --now einheri.service
```

The default unit expects `ein` at `%h/.local/bin/ein`, which is the common user-tool
location. Render a different installed path with `ein service unit --executable /path/to/ein`.

The default bind remains loopback. Do not embed secrets in the unit; use normal environment
or config-file handling outside the unit.
