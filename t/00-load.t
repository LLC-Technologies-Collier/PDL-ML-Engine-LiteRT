use strict;
use warnings;
use Test::More;
use_ok('PDL::ML::Engine::LiteRT');
my $obj = PDL::ML::Engine::LiteRT->new;
isa_ok($obj, 'PDL::ML::Engine::LiteRT');
done_testing;
