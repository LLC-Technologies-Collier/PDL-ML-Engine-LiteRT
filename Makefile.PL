use strict;
use warnings;
use ExtUtils::MakeMaker;
use ExtUtils::CppGuess;
use Alien::LiteRT;
use PDL::Core::Dev;

my $cflags   = Alien::LiteRT->cflags // '';
my $libs     = Alien::LiteRT->libs   // '-lLiteRtRuntimeCApi';
my $guess    = ExtUtils::CppGuess->new;
my %cpp_opts = $guess->makemaker_options;
my $cxx      = $guess->compiler_command || 'g++';
my $cxxflags = ($cpp_opts{CCFLAGS} // '') . ' -std=c++17';

WriteMakefile(
  NAME          => 'PDL::ML::Engine::LiteRT',
  DISTNAME      => 'PDL-ML-Engine-LiteRT',
  VERSION_FROM  => 'lib/PDL/ML/Engine/LiteRT.pm',
  ABSTRACT_FROM => 'lib/PDL/ML/Engine/LiteRT.pm',
  AUTHOR        => 'C.J. Collier <cjac@google.com>',
  LICENSE       => 'perl_5',
  CONFIGURE_REQUIRES => { 'Alien::LiteRT' => '0.011', 'ExtUtils::CppGuess' => '0.26', 'PDL' => '2.080' },
  PREREQ_PM     => { 'PDL' => '2.080' },
  INC           => '-I. ' . PDL::Core::Dev::PDL_INCLUDE() . ' ' . $cflags,
  LIBS          => [ $libs . ' ' . ($guess->linker_flags || '-lstdc++') ],
  XS            => { 'LiteRT.xs' => 'LiteRT.c' },
  OBJECT        => 'LiteRT$(OBJ_EXT) litert_bridge$(OBJ_EXT)',
  clean         => { FILES => '*.o LiteRT.c LiteRT.bs' },
  META_MERGE    => {
    'meta-spec' => { version => 2 },
    resources   => {
      repository => { type => 'git', url => 'https://github.com/PDLPorters/PDL-ML-Engine-LiteRT.git', web => 'https://github.com/PDLPorters/PDL-ML-Engine-LiteRT' },
      bugtracker => { web => 'https://github.com/PDLPorters/PDL-ML-Engine-LiteRT/issues' },
    },
  },
);

package MY;
sub postamble {
  return <<"MAKE";
litert_bridge\$(OBJ_EXT): litert_bridge.cc litert_bridge.h
\t$cxx $cxxflags -O2 -fPIC $cflags -I. -c litert_bridge.cc -o litert_bridge\$(OBJ_EXT)
MAKE
}
