use strict;
use warnings;
use Test::More;
use Test::PDL::ML;
use File::Temp qw(tempdir);
use MIME::Base64 qw(decode_base64);
use PDL::LiteF;
use PDL::ML::Engine::LiteRT;

my $class = 'PDL::ML::Engine::LiteRT';

for my $meth (qw(
    engine_name backend_version available_devices integer_type
    load device inputs outputs run predict CLONE_SKIP
)) {
    can_ok($class, $meth);
}

is($class->engine_name, 'litert', 'engine_name is litert');
ok(defined $class->backend_version && length $class->backend_version, 'backend_version is non-empty');
my @devs = $class->available_devices;
ok(scalar(@devs) >= 1, 'available_devices returns at least one device');
isa_ok($class->integer_type, 'PDL::Type', 'integer_type returns PDL::Type');
is($class->CLONE_SKIP, 1, 'CLONE_SKIP returns 1');

eval { $class->load('/nonexistent/model.tflite', device => 'bogus_device_xyz') };
ok($@, 'load() croaks on unavailable device');

# Minimal valid TFLite v3 ReLU model: float[4] x -> float[4] y = max(0, x)
my $relu_tflite_b64 = <<'END_B64';
CAAAAFRGTDPK////AwAAAPgAAAAgAAAACAAAANwAAAANAAAAcGRsX3JlbHVfdGVzdAAAAAEAAAAU
AAAAAAAOABgABAAIAAwAEAAUAA4AAABgAAAAJAAAABgAAAAkAAAABAAAAAQAAABtYWluAAAAAAEA
AAABAAAAAQAAAAAAAAABAAAAEAAAAAAACgAMAAAABAAIAAoAAAAQAAAABAAAAAEAAAABAAAAAQAA
AAAAAAACAAAAKAAAAAQAAADs////MAAAAAQAAAABAAAAeQAAAAwADAAEAAAAAAAIAAwAAAAQAAAA
BAAAAAEAAAB4AAAAAQAAAAQAAAABAAAACAAAAAQABAAEAAAAAQAAABAAAAAMAAwABwAAAAAACAAM
AAAAAAAAExMAAAA=
END_B64

my $dir   = tempdir(CLEANUP => 1);
my $model = $ENV{PDL_ML_LITERT_MODEL} || "$dir/relu.tflite";
if (!$ENV{PDL_ML_LITERT_MODEL}) {
    open my $fh, '>:raw', $model or die "open $model: $!";
    print {$fh} decode_base64($relu_tflite_b64);
    close $fh;
}

my $in  = float([-2.5, -0.5, 0.0, 3.25]);
my $exp = float([ 0.0,  0.0, 0.0, 3.25]);

is_runner_compliant(
    $class,
    model_path   => $model,
    sample_input => $in,
    load_opts    => { device => 'cpu' },
);

if (!$ENV{PDL_ML_LITERT_MODEL}) {
    my $eng = $class->load($model, device => 'cpu');
    my $out = $eng->predict($in);
    ok(all(abs($out - $exp) < 1e-5), 'ReLU CPU inference output matches [0, 0, 0, 3.25]');
}

done_testing();
