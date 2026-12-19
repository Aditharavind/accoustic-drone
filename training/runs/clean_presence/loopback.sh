set -eu
out=runs/clean_presence
port=$(python -c 'import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
python code/detect_clean.py --live --port "$port" --bind 127.0.0.1 --ips A8=127.0.0.8,B2=127.0.0.2,C9=127.0.0.9 --duration 21 > "$out/live.jsonl" &
pid=$!
for i in $(seq 1 150); do if [ -s "$out/live.jsonl" ]; then break; fi; sleep .1; done
test -s "$out/live.jsonl"
for rec in R001 R002; do
    python code/replay_udp.py --port "$port" --loopback_src --duration 7 --session data_new/20261217/*/data/"$rec"* 
    sleep 1.5
done
wait "$pid"
cat "$out/live.jsonl"
