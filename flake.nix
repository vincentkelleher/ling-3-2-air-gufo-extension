{
  description = "Ling 3.2 Air text model for Gufo";

  # Gufo v0.38.1, the current release (extension API 0.3.x). The extension also
  # builds against 0.36.0; 0.38.1 is what the deployed runtime runs.
  inputs.gufo.url = "github:gufo-org/gufo/512920a9d4ea7146b1ef498c976cca7a38a57836";

  outputs = { self, gufo }: {
    # A Gufo with this extension compiled in. Development builds use the pinned
    # Gufo checkout's own SDK instead (`gufo extension install`), so both routes
    # stay available.
    packages.x86_64-linux.default =
      gufo.packages.x86_64-linux.default.override { extensions = [ self ]; };

    # Gufo plus its extension SDK, for building this repository as a module.
    packages.x86_64-linux.sdk = gufo.packages.x86_64-linux.sdk;
  };
}
