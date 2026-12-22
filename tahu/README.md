# Eclipse Tahu (Sparkplug B), vendored copy

Source: https://github.com/eclipse-tahu/tahu (commit 5736e40), license EPL 2.0 (see LICENCE).

Files:
- sparkplug_b.py, array_packer.py: copied unchanged from python/core
- sparkplug_b.proto: copied from sparkplug_b/
- sparkplug_b_pb2.py: regenerated, because the old generated file in the
  Tahu repo does not load with protobuf 4 or newer.

Regenerate (needs protobuf 6.31.1 or newer at run time):

    python -m pip install "grpcio-tools==1.75.1"
    python -m grpc_tools.protoc -I tahu --python_out=tahu tahu/sparkplug_b.proto

Note: Tahu's addMetric() has a default timestamp that is fixed when the module
is imported. Our scripts always pass the timestamp explicitly.
